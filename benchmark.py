import json
from collections import Counter
from mock_agent import MockAgent
from watchdog import NaiveAlerter, WindowedWatchdog


def main() -> None:
    agent = MockAgent(seed=42)
    naive = NaiveAlerter(latency_limit_ms=1000.0, max_steps=3)
    watchdog = WindowedWatchdog(
        window_size=10,
        p95_latency_threshold_ms=1200.0,
        avg_steps_threshold=3.2,
        tool_error_rate_threshold=0.20,
        cooldown_runs=5,
    )

    silent_failures = 0
    traces = []

    for run_id in range(1, 101):
        # Isolated one-off blips (should NOT page an on-call engineer)
        if run_id in (15, 32, 48):
            fault = "latency_spike"
        # Sustained degradation window (runs 60-79)
        elif 60 <= run_id <= 69:
            fault = "schema_drift"
        elif 70 <= run_id <= 79:
            fault = "retry_storm"
        else:
            fault = None

        trace = agent.run(run_id, fault=fault)
        traces.append(trace)
        if fault is not None:
            silent_failures += 1

        naive.evaluate(trace)
        watchdog.evaluate(trace)

    # Save raw structured trace sample for README reference
    with open("sample_trace.json", "w", encoding="utf-8") as f:
        sample = traces[69]
        json.dump(
            {
                "run_id": sample.run_id,
                "http_status": sample.http_status,
                "total_latency_ms": sample.total_latency_ms,
                "steps": sample.steps,
                "injected_fault": sample.injected_fault,
                "tool_calls": [c.__dict__ for c in sample.tool_calls],
            },
            f,
            indent=2,
        )

    print("\n=== agent-watchdog Benchmark (100 simulated runs) ===")
    print(f"HTTP 200 responses        : {sum(1 for t in traces if t.http_status == 200)} / 100")
    print(f"Actual silent failures    : {silent_failures}")
    print(f"Naive alerts fired        : {len(naive.alerts)}")
    print(f"Windowed watchdog alerts  : {len(watchdog.alerts)}")

    reduction = (1 - len(watchdog.alerts) / max(1, len(naive.alerts))) * 100
    print(f"Alert noise reduction     : {reduction:.1f}%\n")

    print("Windowed Watchdog breakdown:")
    for rule, count in Counter(a.rule for a in watchdog.alerts).items():
        print(f"  - {rule}: {count}")

    print("\nSaved one failing trace to sample_trace.json")


if __name__ == "__main__":
    main()