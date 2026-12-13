"""Lazy-loaded native mini-swe-agent/Pier adapters; no alternate agent loop."""
from __future__ import annotations

import asyncio
from copy import deepcopy
import json
import shlex
import sys
import time

import litellm
import yaml
from minisweagent.agents.default import DefaultAgent
from minisweagent.environments.local import LocalEnvironment
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL
from pier.agents.base import BaseAgent
from pier.agents.installed.mini_swe_agent import convert_mini_swe_agent_to_atif

from .common import digest
from .runtime import _EPISODES, _cancellation, DeepSWEInfrastructureError


class CallbackModel(LitellmModel):
    abort_exceptions = [*LitellmModel.abort_exceptions, asyncio.CancelledError, DeepSWEInfrastructureError]

    def __init__(self, state, **kwargs):
        self.state = state
        # The inference bridge declares deterministic context/provenance/auth
        # failures separately from transient transport failures.
        try:
            from .inference import InferenceLimit, TraceValidationError, InferenceUnavailableError
            self.abort_exceptions = [*self.abort_exceptions, InferenceLimit, TraceValidationError, InferenceUnavailableError]
        except ImportError:
            pass
        super().__init__(**kwargs)

    def _query(self, messages, **kwargs):
        if self.state["cancel"].is_set():
            raise asyncio.CancelledError("Episode cancelled before model call")
        request = {"model": self.config.model_name, "messages": deepcopy(messages), "tools": [deepcopy(BASH_TOOL)],
                   **(self.config.model_kwargs | kwargs)}
        row = {"role": "assistant", "call_index": len(self.state["calls"]), "request": request, "started_at_unix": time.time()}
        try:
            response = self.state["callback"](**deepcopy(request))
            if not isinstance(response, dict) or not isinstance(response.get("id"), str) or not response.get("choices"):
                raise DeepSWEInfrastructureError("Model callback must return a complete OpenAI response with stable id")
            row["response"] = deepcopy(response)
            return litellm.ModelResponse(**response)
        except BaseException as error:
            if self.state["cancel"].is_set() and not isinstance(error, (KeyboardInterrupt, asyncio.CancelledError)):
                row["error"] = "CancelledError: Acting deadline cancelled the model transport"
                raise asyncio.CancelledError("Acting deadline cancelled the model transport") from error
            row["error"] = f"{type(error).__name__}: {error}"
            raise
        finally:
            active_error = sys.exc_info()[1]
            row["duration_seconds"] = time.time() - row["started_at_unix"]
            self.state["calls"].append(row)
            try:
                with (self.state["folder"] / "model_calls.jsonl").open("a") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            except BaseException:
                if active_error is not None:
                    raise active_error from None
                raise


class PierCommandEnvironment:
    def __init__(self, environment, loop, state, env_config):
        self.environment, self.loop, self.state = environment, loop, state
        self.env_config = deepcopy(env_config)
        self.command_results = {}

    def execute(self, action, cwd="", *, timeout=None):
        if self.state["cancel"].is_set():
            raise asyncio.CancelledError("Episode cancelled before command")
        command = action.get("command", "")
        if not isinstance(command, str):
            # The native parser checks the command key, while the environment
            # reports execution type errors as receipts the model can repair.
            message = "The bash command must be a string"
            return {"output": "", "returncode": -1, "exception_info": "An error occurred while executing the command: " + message,
                    "extra": {"exception_type": "TypeError", "exception": message}}
        limit = timeout or self.state["config"]["command_timeout_seconds"]
        cwd = cwd or "/app"
        wrapped = f"timeout -s KILL {int(limit)} bash -c {shlex.quote(command)}"
        future = asyncio.run_coroutine_threadsafe(
            self.environment.exec(command=wrapped, cwd=cwd, env=self.env_config.get("env", {}), timeout_sec=limit + 10), self.loop)
        try:
            completed = future.result(timeout=limit + 20)
            output = {"output": (completed.stdout or "") + (completed.stderr or ""), "returncode": completed.return_code, "exception_info": ""}
        except TimeoutError as error:
            future.cancel()
            output = {"output": "", "returncode": -1, "exception_info": f"Command timeout after {limit}s", "extra": {"exception_type": type(error).__name__}}
        fingerprint = digest([cwd, command, output])
        call_index = self.state["calls"][-1]["call_index"]
        first_call, previous_count = self.command_results.get(fingerprint, (call_index, 0))
        self.command_results[fingerprint] = (first_call, previous_count + 1)
        if previous_count:
            with (self.state["folder"] / "command_repetitions.jsonl").open("a") as stream:
                stream.write(json.dumps({"command_result_sha256": fingerprint, "first_model_call_index": first_call,
                                         "model_call_index": call_index, "occurrences": previous_count + 1}) + "\n")
        # Reuse mini's exact completion marker/exit-status handling.
        LocalEnvironment._check_finished(self, output)
        return output

    def get_template_vars(self, **kwargs):
        # Report the acting environment, never host credentials/os.environ.
        return {**self.state["platform"], **self.env_config, **kwargs}

    def serialize(self):
        return {"info": {"config": {"environment": self.env_config, "environment_type": "PierCommandEnvironment"}}}


class NativeMiniAgent(BaseAgent):
    SUPPORTS_ATIF = True

    def __init__(self, *, episode_token, **kwargs):
        super().__init__(**kwargs)
        self.state = _EPISODES[episode_token]

    @staticmethod
    def name():
        return "mini-swe-agent"

    def version(self):
        return "2.4.6"

    async def setup(self, environment):
        # No source, model credentials, tests or reference solution is uploaded.
        check = await environment.exec(command="test ! -e /tests && test ! -e /solution && cd /app && git rev-parse HEAD", timeout_sec=30)
        if check.return_code != 0:
            raise DeepSWEInfrastructureError("Acting image exposes verifier/solution files or lacks its pristine Git checkout")
        self.state["initial_head"] = (check.stdout or "").strip()
        base = str(self.state["task"].config.metadata["base_commit_hash"])
        resolved = await environment.exec(command=f"cd /app && git rev-parse {shlex.quote(base + '^{commit}')}" , timeout_sec=30)
        if resolved.return_code != 0 or (resolved.stdout or "").strip() != self.state["initial_head"]:
            raise DeepSWEInfrastructureError("Acting checkout HEAD does not match the native declared base commit")
        self.state["resolved_base_commit"] = (resolved.stdout or "").strip()
        locked = self.state["config"]["image_lock_entry"].get("resolved_base_commit")
        if locked is not None and locked != self.state["resolved_base_commit"]:
            raise DeepSWEInfrastructureError("Acting checkout differs from the image lock's resolved base commit")
        platform = await environment.exec(command="uname -s; uname -r; uname -v; uname -m", timeout_sec=30)
        fields = (platform.stdout or "").splitlines()
        if platform.return_code != 0 or len(fields) != 4:
            raise DeepSWEInfrastructureError("Cannot read the acting container's native system information")
        self.state["platform"] = dict(zip(("system", "release", "version", "machine"), fields))
        timeout = await environment.exec(command="command -v timeout", timeout_sec=30)
        if timeout.return_code != 0:
            raise DeepSWEInfrastructureError("Acting image must provide timeout to enforce native command deadlines")
        self.state["command_policy"] = {"timeout_seconds": self.state["config"]["command_timeout_seconds"],
                                        "wrapper": "timeout -s KILL <budget> bash -c <shell-quoted-native-command>",
                                        "timeout_binary": (timeout.stdout or "").strip()}

    async def run(self, instruction, environment, context):
        from minisweagent import package_dir

        native_config = yaml.safe_load((package_dir / "config" / "mini.yaml").read_text())
        agent_config = dict(native_config["agent"])
        agent_config.pop("mode", None)  # CLI-only confirmation mode; Pier uses --yolo.
        agent_config.update(step_limit=self.state["config"]["max_agent_turns"] or 0, cost_limit=0,
                            output_path=self.logs_dir / "mini-swe-agent.trajectory.json")
        model_config = dict(native_config["model"])
        model_config["model_kwargs"] = model_config.get("model_kwargs", {}) | self.state["config"]["model_kwargs"]
        model_config.update(model_name=self.model_name, cost_tracking="ignore_errors", litellm_model_registry=None)
        model = CallbackModel(self.state, **model_config)
        mini_environment = PierCommandEnvironment(environment, asyncio.get_running_loop(), self.state, native_config.get("environment", {}))
        agent = DefaultAgent(model, mini_environment, **agent_config)
        self.state["native_agent"] = agent
        worker = asyncio.create_task(asyncio.to_thread(agent.run, instruction))
        try:
            output = await asyncio.shield(worker)
            self.state["exit_status"] = output.get("exit_status")
        except asyncio.CancelledError:
            self.state["cancel"].set()
            cancel_callback = getattr(self.state["callback"], "cancel", None)
            if callable(cancel_callback):
                try:
                    result = await asyncio.to_thread(cancel_callback)
                    if hasattr(result, "__await__"):
                        await result
                    self.state["callback_cancelled"] = True
                except BaseException as error:
                    self.state["callback_cancel_error"] = f"{type(error).__name__}: {error}"
            try:
                await asyncio.shield(worker)
            except BaseException:
                pass
            raise
        except Exception as error:
            cancellation = _cancellation(error)
            if cancellation is not None:
                raise cancellation from None
            # A context limit is a censored native snapshot, not a business
            # failure or a reason to fabricate another assistant response.
            if type(error).__name__ != "InferenceLimit" or not hasattr(error, "classification"):
                raise
            self.state["censored"] = error.classification
            self.state["exit_status"] = "InferenceLimit"
        finally:
            active_error = sys.exc_info()[1]
            try:
                data = agent.save(agent.config.output_path)
                context.n_agent_steps = len([row for row in self.state["calls"] if row.get("response")])
                context.cost_usd = agent.cost
                context.metadata = {"native_exit_status": self.state.get("exit_status"), "initial_head": self.state.get("initial_head")}
                atif = convert_mini_swe_agent_to_atif(data, self.state["trial_name"])
                (self.logs_dir / "trajectory.json").write_text(atif.model_dump_json(indent=2))
            except BaseException:
                if active_error is None:
                    raise
