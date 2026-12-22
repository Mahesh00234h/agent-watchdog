from collections import deque
from dataclasses import dataclass
from typing import Deque, List
from mock_agent import AgentRunTrace


@dataclass
class AlertEvent:
    run_id: int
    rule: str
    value: float
    threshold: float


class NaiveAlerter:
    """Fires immediately on any single slow call, error, or extra step."""

    def __init__(self, latency_limit_ms: float = 1000.0, max_steps: int = 3):
        self.latency_limit_ms = latency_limit_ms
        self.max_steps = max_steps
        self.alerts: List[AlertEvent] = []

    def evaluate(self, trace: AgentRunTrace) -> None:
        if trace.total_latency_ms > self.latency_limit_ms:
            self.alerts.append(AlertEvent(trace.run_id, "single_latency_breach", trace.total_latency_ms, self.latency_limit_ms))
        if trace.steps > self.max_steps:
            self.alerts.append(AlertEvent(trace.run_id, "single_step_spike", trace.steps, self.max_steps))
        if any(c.status == "error" for c in trace.tool_calls):
            self.alerts.append(AlertEvent(trace.run_id, "single_tool_error", 1.0, 0.0))


class WindowedWatchdog:
    """Sliding-window detector that tracks p95 latency, step anomaly, and tool failure rate."""

    def __init__(
        self,
        window_size: int = 10,
        p95_latency_threshold_ms: float = 1200.0,
        avg_steps_threshold: float = 3.2,
        tool_error_rate_threshold: float = 0.20,
        cooldown_runs: int = 5,
    ):
        self.window: Deque[AgentRunTrace] = deque(maxlen=window_size)
        self.p95_threshold = p95_latency_threshold_ms
        self.avg_steps_threshold = avg_steps_threshold
        self.error_rate_threshold = tool_error_rate_threshold
        self.cooldown_runs = cooldown_runs
        self.last_alert_run = {}
        self.alerts: List[AlertEvent] = []

    def _can_alert(self, rule: str, run_id: int) -> bool:
        last = self.last_alert_run.get(rule, -999)
        return (run_id - last) >= self.cooldown_runs

    def _record_alert(self, run_id: int, rule: str, value: float, threshold: float) -> None:
        self.alerts.append(AlertEvent(run_id, rule, round(value, 2), threshold))
        self.last_alert_run[rule] = run_id

    def evaluate(self, trace: AgentRunTrace) -> None:
        self.window.append(trace)
        if len(self.window) < self.window.maxlen:
            return

        # 1. p95 Latency breach
        latencies = sorted(t.total_latency_ms for t in self.window)
        p95_idx = int(0.95 * (len(latencies) - 1))
        p95_latency = latencies[p95_idx]
        if p95_latency > self.p95_threshold and self._can_alert("p95_latency_breach", trace.run_id):
            self._record_alert(trace.run_id, "p95_latency_breach", p95_latency, self.p95_threshold)

        # 2. Step/Loop anomaly (rolling mean)
        avg_steps = sum(t.steps for t in self.window) / len(self.window)
        if avg_steps > self.avg_steps_threshold and self._can_alert("step_loop_anomaly", trace.run_id):
            self._record_alert(trace.run_id, "step_loop_anomaly", avg_steps, self.avg_steps_threshold)

        # 3. Tool-call failure rate
        all_calls = [c for t in self.window for c in t.tool_calls]
        error_rate = sum(1 for c in all_calls if c.status == "error") / len(all_calls)
        if error_rate > self.error_rate_threshold and self._can_alert("tool_error_rate_spike", trace.run_id):
            self._record_alert(trace.run_id, "tool_error_rate_spike", error_rate, self.error_rate_threshold)