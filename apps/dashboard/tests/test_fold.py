import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from fold import PRICES, Fold, brief, definitions, fold, response_cost, ts_type

FIXTURES = HERE.parent / "fixtures"


def load(name):
    lines = (FIXTURES / name).read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def usage(inp, cached=0, write=0, out=0):
    return {
        "input_tokens": inp,
        "input_tokens_details": {"cached_tokens": cached, "cache_write_tokens": write},
        "output_tokens": out,
    }


class RecordedRunTests(unittest.TestCase):
    """A real 65 second voice run with tools and agents, recorded before config."""

    def setUp(self):
        self.events = load("recorded-voice-agents.jsonl")

    def test_cost_matches_the_measured_run(self):
        state = fold(self.events, "gpt-6.3-astra").snapshot()
        self.assertEqual(state["backend"]["responses"], 12)
        self.assertAlmostEqual(state["cost"]["backend"], 0.449, delta=0.002)
        self.assertAlmostEqual(state["cost"]["live"], 0.076, delta=0.001)
        self.assertAlmostEqual(
            state["cost"]["total"],
            state["cost"]["live"] + state["cost"]["backend"],
            places=3,
        )
        self.assertEqual(state["cost"]["seconds"], 65)
        self.assertTrue(state["backend"]["assumed"])

    def test_backend_is_not_priced_when_the_model_is_unknown(self):
        state = fold(self.events).snapshot()
        self.assertIsNone(state["backend"]["model"])
        self.assertFalse(state["backend"]["priced"])
        self.assertIsNone(state["cost"]["backend"])
        self.assertEqual(state["cost"]["total"], state["cost"]["live"])
        self.assertEqual(state["backend"]["tokens"]["output"], 227)
        self.assertFalse(state["modes"]["has_config"])

    def test_response_times(self):
        times = fold(self.events).snapshot()["times"]
        # Four spoken questions, each answered within about a second.
        self.assertEqual(times["voice"]["n"], 4)
        self.assertAlmostEqual(times["voice"]["recent"][0], 1.01, delta=0.05)
        self.assertLess(times["voice"]["max"], 1.2)
        # Five delegations. The first took four backend responses.
        self.assertEqual(times["delegation"]["n"], 5)
        self.assertAlmostEqual(times["delegation"]["recent"][0], 6.0, delta=0.05)
        # Tool starts were not recorded in this run.
        self.assertEqual(times["tool"]["n"], 0)

    def test_tools_agents_and_state(self):
        state = fold(self.events).snapshot()
        self.assertEqual(len(state["tools"]), 7)
        self.assertEqual(state["tools"][0]["name"], "create_agent")
        self.assertIsNone(state["tools"][0]["ms"])
        self.assertEqual(state["agents"], [])  # scout was deleted, so it left the panel
        self.assertEqual(state["session"]["state"], "closed")
        self.assertEqual(state["session"]["frames"], 247)
        self.assertEqual(state["activity"]["label"], "closed")
        self.assertFalse(any(state["activity"][k] for k in ("person", "model", "tool")))

    def test_speech_is_joined_into_lines(self):
        state = fold(self.events).snapshot()
        person = [s["text"] for s in state["stream"] if s["kind"] == "person"]
        self.assertEqual(len(person), 4)
        self.assertIn("Start an agent named Scout", person[0])
        self.assertEqual(len(state["timeline"]["person"]), 4)


class HerdrRunTests(unittest.TestCase):
    """A real herdr mode run: a pi agent created, steered, viewed and deleted by
    voice. It has config, tool_call, stats, raw, usage updates and delegation ids."""

    def setUp(self):
        self.events = load("herdr-voice-agent.jsonl")

    def upto(self, t):
        return fold([e for e in self.events if e["t"] <= t])

    def test_fixture_holds_nothing_personal(self):
        text = (FIXTURES / "herdr-voice-agent.jsonl").read_text(encoding="utf-8")
        self.assertNotIn("indydevdan", text.lower())
        self.assertIn("/Users/dev/", text)

    def test_cost_matches_the_measured_run(self):
        state = fold(self.events).snapshot()
        self.assertEqual(state["backend"]["responses"], 8)
        self.assertAlmostEqual(state["cost"]["backend"], 0.416, delta=0.001)
        self.assertEqual(state["cost"]["seconds"], 105)
        self.assertAlmostEqual(state["cost"]["live"], 0.123, delta=0.001)
        self.assertFalse(state["backend"]["assumed"])
        self.assertTrue(state["backend"]["priced"])

    def test_config_fills_session_modes_and_model(self):
        state = self.upto(20).snapshot(20)
        self.assertEqual(state["modes"]["agent_mode"], "herdr")
        self.assertEqual(state["modes"]["delegation"], "responses")
        self.assertEqual(state["modes"]["input"], "typed")
        self.assertEqual(state["modes"]["target"], "test card")
        self.assertEqual(len(state["modes"]["tools"]), 8)
        self.assertIn("send_keys", state["modes"]["tools"])
        self.assertEqual(state["backend"]["model"], "gpt-6.3-astra")
        self.assertEqual(state["backend"]["effort"], "low")
        self.assertEqual(state["session"]["limit_seconds"], 300)
        self.assertIsNotNone(state["session"]["wall"])

    def test_billed_seconds_follow_the_server_while_live(self):
        # The server said 44 active seconds at 45.36. Five seconds on it is 48.6.
        state = self.upto(50).snapshot(50)
        self.assertEqual(state["cost"]["seconds"], 48.6)
        self.assertAlmostEqual(state["cost"]["live"], 48.6 / 60 * 0.07, places=3)
        self.assertAlmostEqual(state["session"]["context_ratio"], 0.0653, places=3)
        end = fold(self.events).snapshot()
        self.assertAlmostEqual(end["session"]["context_ratio"], 0.1414, places=3)

    def test_a_running_tool_lights_tool_and_backend(self):
        # create_agent was called at 12.4 and returned at 17.06.
        state = self.upto(14).snapshot(14.4)
        self.assertEqual(state["session"]["state"], "live")
        self.assertEqual(state["activity"]["label"], "tool running")
        self.assertTrue(state["activity"]["tool"] and state["activity"]["backend"])
        self.assertEqual(state["tools"][0]["state"], "running")
        self.assertEqual(state["tools"][0]["ms"], 2000)
        self.assertTrue(state["timeline"]["tool"][0]["open"])

    def test_responses_pair_with_delegations_by_id(self):
        done = fold(self.events)
        self.assertEqual(len(done.delegations), 4)
        self.assertTrue(all(d["id"] and d["responses"] == 2 for d in done.delegations))
        times = done.snapshot()["times"]
        # The response that asked for the slow tool (12.75) is not the final one.
        self.assertIsNone(self.upto(18).delegations[0]["done"])
        self.assertEqual(times["delegation"]["recent"][0], round(18.621 - 10.749, 3))
        self.assertEqual(times["delegation"]["n"], 4)

    def test_tool_times_come_from_the_events(self):
        state = fold(self.events).snapshot()
        self.assertEqual(
            [(t["name"], t["ms"], t["state"]) for t in state["tools"]],
            [
                ("create_agent", 4657, "ok"),
                ("steer_agent", 613, "ok"),
                ("view_agent", 1581, "ok"),
                ("delete_agent", 406, "ok"),
            ],
        )
        self.assertEqual(state["times"]["tool"]["max"], 4.657)
        self.assertEqual(state["times"]["voice"]["n"], 4)

    def test_agent_rows_carry_kind_voice_and_outcome(self):
        early = self.upto(20).snapshot(20)["agents"][0]
        self.assertEqual(
            (early["name"], early["kind"], early["status"]), ("scout", "pi", "working")
        )
        self.assertTrue(early["voice"])
        self.assertEqual(early["workspace"], "live-agents")
        # agent_update reports the outcome of the work, not the agent's state.
        self.assertEqual(self.upto(50).snapshot(50)["agents"][0]["status"], "finished")
        viewed = self.upto(81).snapshot(81)["agents"][0]
        self.assertEqual((viewed["status"], viewed["cost"]), ("idle", 0.0416))
        self.assertEqual(viewed["model"], "gpt-6.1-terra")
        self.assertEqual(
            fold(self.events).snapshot()["agents"], []
        )  # deleted at the end

    def test_stats_usage_and_raw_events_stay_out_of_the_way(self):
        state = fold(self.events).snapshot()
        counts = dict(fold(self.events).counts)
        self.assertEqual(counts["stats"], 21)
        self.assertEqual(counts["session.usage.updated"], 7)
        self.assertEqual(counts["raw response.created"], 8)
        self.assertEqual(state["session"]["frames"], 424)
        kinds = {s["kind"] for s in state["stream"]}
        self.assertNotIn("other", kinds)
        # A burst of backend stream events is one line.
        raw = [s["text"] for s in state["stream"] if s["kind"] == "raw"]
        self.assertIn("created", raw)
        self.assertLess(len(raw), 20)
        self.assertEqual(state["session"]["state"], "closed")


CREATE_SPEC = {
    "name": "create_agent",
    "description": "Open a pane.",
    "parameters": {
        "type": "object",
        "properties": {
            "name": {"type": "string", "description": "Short name."},
            "kind": {"type": "string", "enum": ["pi", "terminal"]},
            "directory": {"type": ["string", "null"]},
            "keys": {"type": "array", "items": {"type": "string"}},
            "note": {"type": "string"},
        },
        "required": ["name", "kind", "directory", "keys"],
    },
    "returns": "Agent",
}


class DefinitionTests(unittest.TestCase):
    """The Tools section: both models' tools as TypeScript function definitions."""

    def test_json_schema_becomes_typescript(self):
        self.assertEqual(ts_type({"type": "string"}), "string")
        self.assertEqual(ts_type({"type": "integer"}), "number")
        self.assertEqual(ts_type({"type": ["string", "null"]}), "string | null")
        self.assertEqual(
            ts_type({"type": "string", "enum": ["pi", "terminal"]}), '"pi" | "terminal"'
        )
        self.assertEqual(
            ts_type({"type": "array", "items": {"type": "string"}}), "string[]"
        )
        union = {"type": "array", "items": {"type": ["string", "null"]}}
        self.assertEqual(ts_type(union), "(string | null)[]")
        nested = {
            "type": "object",
            "properties": {"a": {"type": "boolean"}, "b": {"type": "number"}},
            "required": ["a"],
        }
        self.assertEqual(ts_type(nested), "{ a: boolean; b?: number }")
        self.assertEqual(ts_type({}), "unknown")
        self.assertEqual(ts_type(None), "unknown")

    def test_delegate_comes_first_then_the_backend_tools(self):
        config = {
            "delegation": "responses",
            "live_model": "gpt-live-1.2",
            "backend_model": "gpt-6.3-astra",
            "tools": ["create_agent"],
            "tool_specs": [CREATE_SPEC],
            "types": {"Agent": "{ agent: string }"},
        }
        found = definitions(config)
        live, backend = found["groups"]
        self.assertEqual(
            (live["owner"], live["title"]), ("model", "gpt-live-1.2, built in")
        )
        self.assertEqual([t["name"] for t in live["tools"]], ["delegate"])
        self.assertIn("does not document", live["note"])
        self.assertEqual(
            (backend["owner"], backend["title"]),
            ("backend", "gpt-6.3-astra, run by live.py"),
        )
        tool = backend["tools"][0]
        self.assertEqual((tool["name"], tool["returns"]), ("create_agent", "Agent"))
        self.assertEqual(
            [(p["name"], p["type"], p["optional"]) for p in tool["params"]],
            [
                ("name", "string", False),
                ("kind", '"pi" | "terminal"', False),
                ("directory", "string | null", False),
                ("keys", "string[]", False),
                ("note", "string", True),
            ],
        )
        self.assertEqual(tool["params"][0]["about"], "Short name.")
        self.assertEqual(
            found["types"], [{"name": "Agent", "body": "{ agent: string }"}]
        )
        self.assertEqual(found["count"], 2)

    def test_older_runs_show_names_only_and_no_config_shows_nothing(self):
        named = definitions({"delegation": "responses", "tools": ["save_note"]})
        self.assertEqual(
            named["groups"][1]["tools"],
            [{"name": "save_note", "about": "", "params": None, "returns": None}],
        )
        self.assertIn("did not record parameters", named["groups"][1]["note"])
        self.assertEqual(definitions({}), {"groups": [], "types": [], "count": 0})

    def test_sample_run_carries_every_tool_definition(self):
        events = [
            json.loads(line)
            for line in (FIXTURES / "herdr-voice-agent.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        found = fold(events).snapshot()["modes"]["definitions"]
        names = [t["name"] for g in found["groups"] for t in g["tools"]]
        self.assertEqual(names[:3], ["delegate", "save_note", "create_agent"])
        self.assertEqual(found["count"], 9)
        self.assertTrue(
            all(
                t["params"] is not None and t["returns"]
                for g in found["groups"]
                for t in g["tools"]
            )
        )
        self.assertEqual([t["name"] for t in found["types"]], ["Agent", "AgentView"])


class StandbyRunTests(unittest.TestCase):
    """A real run with standby on: speech woke it twice, and quiet paused it twice."""

    @classmethod
    def setUpClass(cls):
        lines = (
            (FIXTURES / "standby-run.jsonl").read_text(encoding="utf-8").splitlines()
        )
        cls.events = [json.loads(line) for line in lines]

    def upto(self, t):
        return fold([e for e in self.events if e["t"] <= t])

    def test_standby_time_is_priced_at_the_standby_rate(self):
        cost = fold(self.events).snapshot()["cost"]
        # Paused from 12.3 to 27.5 and from 35.3 to the close at 48.6: 28.5 real seconds.
        self.assertEqual((cost["active_seconds"], cost["paused_seconds"]), (20, 27.5))
        self.assertAlmostEqual(cost["standby"], 27.5 / 60 * 0.02, places=4)
        self.assertAlmostEqual(cost["audio"] + cost["video"], 20 / 60 * 0.07, places=3)
        self.assertAlmostEqual(cost["live"], 0.0325, places=3)
        self.assertIsNone(cost["billing"])  # the run has ended
        self.assertEqual(cost["standby_after"], 5)

    def test_the_page_can_tell_which_rate_is_billed_right_now(self):
        waiting = self.upto(20).snapshot(20)
        self.assertEqual(waiting["session"]["state"], "standby")
        self.assertEqual(waiting["cost"]["billing"], "standby")
        talking = self.upto(30).snapshot(30)
        self.assertEqual(talking["session"]["state"], "live")
        self.assertEqual(talking["cost"]["billing"], "active")
        # Between two server reports, standby seconds keep counting as standby.
        early, late = (
            self.upto(16).snapshot(16)["cost"],
            self.upto(16).snapshot(26)["cost"],
        )
        self.assertEqual(late["active_seconds"], early["active_seconds"])
        self.assertEqual(late["paused_seconds"], early["paused_seconds"] + 10)

    def test_pause_and_resume_show_in_the_stream(self):
        texts = [line["text"] for line in fold(self.events).snapshot()["stream"]]
        self.assertEqual(
            sum("standby started: billed $0.02 a minute" in t for t in texts), 2
        )
        self.assertEqual(
            sum("active again: billed $0.07 a minute" in t for t in texts), 1
        )


class FoldRuleTests(unittest.TestCase):
    def run_events(self, *events):
        return fold([{"t": t, "event": name, **fields} for t, name, fields in events])

    def test_response_cost_formula(self):
        price = PRICES["gpt-6.3-astra"]
        cost = response_cost(usage(10220, 0, 9603, 38), price)
        self.assertAlmostEqual(cost, (617 * 8 + 9603 * 10 + 38 * 40) / 1e6)
        cached = response_cost(usage(10319, 9603, 99, 19), price)
        self.assertAlmostEqual(cached, (617 * 8 + 9603 * 0.4 + 99 * 10 + 19 * 40) / 1e6)

    def test_unlisted_model_shows_no_price(self):
        state = self.run_events(
            (0, "config", {"backend_model": "gpt-9-unknown"}),
            (1, "session.started", {"model": "gpt-live-1.2"}),
            (2, "response.completed", {"usage": usage(1000, out=10)}),
        ).snapshot(61)
        self.assertFalse(state["backend"]["priced"])
        self.assertIsNone(state["cost"]["backend"])
        self.assertAlmostEqual(state["cost"]["total"], 0.07, places=3)

    def test_old_runs_reopen_a_delegation_when_the_tool_result_comes_late(self):
        # No tool_call event: the response that asked for the tool arrives first.
        state = self.run_events(
            (1, "session.delegation.created", {}),
            (2, "response.completed", {"usage": usage(10)}),
            (5, "tool", {"name": "create_agent", "arguments": "{}", "result": {}}),
            (6, "response.completed", {"usage": usage(10)}),
        )
        self.assertEqual([d["done"] for d in state.delegations], [6])
        self.assertEqual(state.delegations[0]["responses"], 2)

    def test_voice_reply_ignores_late_transcript_fragments(self):
        state = self.run_events(
            (10.0, "session.input_transcript.delta", {"delta": " Summar"}),
            (10.4, "session.output_transcript.delta", {"delta": "The left"}),
            (10.5, "session.input_transcript.delta", {"delta": "ize them"}),
            (10.6, "session.output_transcript.delta", {"delta": " shows notes."}),
            (20.0, "session.input_transcript.delta", {"delta": " And the right"}),
            (20.9, "session.output_transcript.delta", {"delta": "A test run."}),
        )
        self.assertEqual([round(v, 2) for v in state.voice], [0.4, 0.9])

    def test_error_ends_the_run_as_failed_and_closes_open_calls(self):
        state = self.run_events(
            (1, "session.started", {"model": "m"}),
            (5, "session.delegation.created", {"id": "d1"}),
            (
                6,
                "tool_call",
                {"call_id": "c1", "name": "steer_agent", "arguments": "{}"},
            ),
            (9, "error", {"message": "WebRTC failed"}),
            (9.2, "stopped", {"frames": 30, "samples": 0}),
        ).snapshot(500)
        self.assertEqual(state["session"]["state"], "failed")
        self.assertEqual(state["session"]["error"], "WebRTC failed")
        self.assertEqual(state["session"]["clock"], 9.2)
        self.assertEqual(state["activity"]["label"], "failed")
        # Billing stops at the end of the run, not at the time of viewing.
        self.assertAlmostEqual(state["cost"]["live"], 8.2 / 60 * 0.07, places=4)
        self.assertEqual(state["tools"][0]["state"], "unfinished")
        self.assertIsNone(state["tools"][0]["ms"])
        self.assertFalse(any(span["open"] for span in state["timeline"]["tool"]))

    def test_a_tool_error_is_marked_and_a_null_error_is_not(self):
        state = self.run_events(
            (
                1,
                "tool_call",
                {"call_id": "a", "name": "steer_agent", "arguments": "{}"},
            ),
            (
                1.5,
                "tool",
                {
                    "call_id": "a",
                    "name": "steer_agent",
                    "result": {"error": "LookupError: No agent named 'scoot'."},
                },
            ),
            (2, "tool_call", {"call_id": "b", "name": "view_agent", "arguments": "{}"}),
            (
                2.5,
                "tool",
                {
                    "call_id": "b",
                    "name": "view_agent",
                    "result": {"agent": "scout", "status": "idle", "error": None},
                },
            ),
        ).snapshot()
        self.assertEqual([t["state"] for t in state["tools"]], ["error", "ok"])
        self.assertIn("No agent named", state["tools"][0]["result"])
        self.assertEqual(state["tools"][0]["ms"], 500)

    def test_interleaved_delegations_pair_by_id(self):
        state = self.run_events(
            (1, "session.delegation.created", {"id": "A"}),
            (2, "session.delegation.created", {"id": "B"}),
            (3, "response.completed", {"usage": usage(10), "delegation": "B"}),
            (7, "response.completed", {"usage": usage(10), "delegation": "A"}),
        )
        self.assertEqual(
            [(d["id"], d["done"]) for d in state.delegations], [("A", 7), ("B", 3)]
        )
        self.assertEqual(state.snapshot()["times"]["delegation"]["recent"], [6, 1])

    def test_runs_without_ids_use_the_oldest_waiting_delegation(self):
        state = self.run_events(
            (1, "session.delegation.created", {}),
            (2, "session.delegation.created", {}),
            (3, "response.completed", {"usage": usage(10)}),
            (7, "response.completed", {"usage": usage(10)}),
        )
        self.assertEqual([d["done"] for d in state.delegations], [3, 7])

    def test_agent_outcomes_and_the_whole_herdr_list(self):
        rows = [
            {
                "agent": "scout",
                "kind": "pi",
                "status": "working",
                "started_by_voice": True,
            },
            {
                "agent": "claude",
                "kind": "claude",
                "status": "done",
                "started_by_voice": False,
            },
            {
                "agent": "tests",
                "kind": "terminal",
                "status": "idle",
                "started_by_voice": True,
            },
        ]
        events = [
            (1, "tool", {"name": "list_agents", "result": {"agents": rows}}),
            (
                2,
                "agent_update",
                {
                    "agent": "scout",
                    "status": "needs input",
                    "text": "Approve the delete?",
                },
            ),
            (
                3,
                "tool",
                {"name": "delete_agent", "result": {"agent": "tests", "deleted": True}},
            ),
        ]
        agents = self.run_events(*events).snapshot()["agents"]
        self.assertEqual(
            [(a["name"], a["kind"], a["status"], a["voice"]) for a in agents],
            [
                ("scout", "pi", "needs input", True),
                ("claude", "claude", "done", False),
            ],  # tests was deleted, so it is gone
        )
        self.assertEqual(agents[0]["detail"], "Approve the delete?")
        # A later list is the whole truth: an agent it leaves out is gone.
        events.append(
            (4, "tool", {"name": "list_agents", "result": {"agents": rows[:1]}})
        )
        later = self.run_events(*events).snapshot()["agents"]
        self.assertEqual([a["name"] for a in later], ["scout"])

    def test_usage_updates_before_a_close(self):
        live = self.run_events(
            (1, "session.started", {"model": "m"}),
            (
                16,
                "session.usage.updated",
                {
                    "usage": {"active_seconds": 15, "paused_seconds": 0, "seconds": 15},
                    "context_ratio": 0.9,
                },
            ),
        )
        self.assertEqual(live.snapshot(26)["cost"]["seconds"], 25)
        self.assertEqual(live.snapshot(26)["session"]["context_ratio"], 0.9)
        self.assertFalse(any(s["kind"] == "other" for s in live.snapshot()["stream"]))

    def test_sentences_after_a_pause_get_a_space(self):
        state = self.run_events(
            (1.0, "session.output_transcript.delta", {"delta": "Deleting Scout now."}),
            (2.2, "session.output_transcript.delta", {"delta": "Scout"}),
            (2.3, "session.output_transcript.delta", {"delta": " is gone."}),
        ).snapshot()
        self.assertEqual(
            state["stream"][0]["text"], "Deleting Scout now. Scout is gone."
        )

    def test_speaking_fades_after_two_seconds(self):
        state = self.run_events(
            (1, "session.started", {"model": "m"}),
            (3, "session.input_transcript.delta", {"delta": " Hello"}),
        )
        self.assertEqual(state.snapshot(3.5)["activity"]["label"], "person speaking")
        self.assertTrue(state.snapshot(3.5)["activity"]["person"])
        self.assertEqual(state.snapshot(6)["activity"]["label"], "idle")

    def test_states(self):
        self.assertEqual(Fold().snapshot()["session"]["state"], "connecting")
        live = self.run_events((1, "session.started", {"model": "m"}))
        self.assertEqual(live.snapshot(5)["session"]["state"], "live")
        self.assertEqual(live.snapshot(5)["session"]["clock"], 5)
        stalled = live.snapshot(900, lost=True)
        self.assertEqual(stalled["session"]["state"], "stalled")
        self.assertEqual(stalled["session"]["clock"], 1)
        live.add({"t": 9, "event": "stopped", "frames": 3, "samples": 4})
        self.assertEqual(live.snapshot(900)["session"]["state"], "closed")
        self.assertEqual(live.snapshot(900)["session"]["clock"], 9)

    def test_server_usage_sets_the_billed_time(self):
        state = self.run_events(
            (1, "session.started", {"model": "m"}),
            (
                200,
                "session.closed",
                {
                    "usage": {
                        "active_seconds": 120,
                        "paused_seconds": 60,
                        "seconds": 180,
                    }
                },
            ),
        ).snapshot()
        self.assertAlmostEqual(state["cost"]["audio"], 0.10)
        self.assertAlmostEqual(state["cost"]["video"], 0.04)
        # The server counts standby at 0.4 of real time: 60 reported is 150 real seconds.
        self.assertEqual(state["cost"]["paused_seconds"], 150)
        self.assertAlmostEqual(state["cost"]["standby"], 0.05)
        self.assertAlmostEqual(state["cost"]["live"], 0.19)

    def test_unknown_events_and_bad_fields_do_not_break_the_fold(self):
        state = self.run_events(
            (1, "something.new", {"detail": "x"}),
            (
                "soon",
                "tool",
                {"name": "odd", "arguments": "not json", "result": "text"},
            ),
            (3, "raw", {"type": "a"}),
            (4, "raw", {"type": "a"}),
        ).snapshot()
        lines = [(s["kind"], s["text"]) for s in state["stream"]]
        self.assertEqual(lines[0][0], "other")
        self.assertEqual(lines[1][0], "tool")
        self.assertEqual(lines[2], ("raw", "a ×2"))
        self.assertEqual(state["tools"][0]["arguments"], "not json")

    def test_agent_lists_are_learned_from_tool_results(self):
        state = self.run_events(
            (
                1,
                "tool",
                {
                    "name": "list_agents",
                    "arguments": "{}",
                    "result": {
                        "agents": [
                            {"agent": "scout", "status": "working", "task": "count"},
                            {"name": "term", "status": "idle"},
                        ]
                    },
                },
            ),
        ).snapshot()
        self.assertEqual(
            [(a["name"], a["status"]) for a in state["agents"]],
            [("scout", "working"), ("term", "idle")],
        )

    def test_backend_rows_show_what_it_wrote_with_tokens_and_cost_after(self):
        use = usage(1000, out=10)
        wrote = "Scout is idle.\n\nPath   is working."
        task = '{"name":"scout","kind":"pi","task":"Count the files.","directory":null}'
        asked = {"name": "create_agent", "arguments": task}

        def done(t, **fields):
            return (t, "response.completed", {"usage": use, **fields})

        state = self.run_events(
            (0, "config", {"backend_model": "gpt-6.3-astra"}),
            (1, "session.delegation.created", {"id": "item_1"}),
            done(2, text="", calls=[asked]),
            done(3, text=wrote, calls=[]),
            done(4, text="", calls=["list_agents"]),  # recorded before arguments
            done(5),  # recorded before text was logged
        ).snapshot()
        rows = [
            (r["text"], r["meta"]) for r in state["stream"] if r["kind"] == "backend"
        ]
        spent = "1,000 in, 10 out, $0.0084"
        self.assertEqual(
            rows[1:],
            [
                (
                    "asks for create_agent: name=scout, kind=pi, task=Count the files.",
                    spent,
                ),
                ("Scout is idle.\nPath is working.", spent),  # line breaks stay
                ("asks for list_agents", spent),
                ("backend response", spent),
            ],
        )
        self.assertIsNone(state["stream"][0].get("meta"))

    def test_server_rows_show_only_created_and_text(self):
        def raw(t, kind, said=None):
            carried = {"detail": said} if said else {}
            return (t, "raw", {"type": f"response.event:response.{kind}"} | carried)

        asked = 'name=create_agent, arguments={"name":"scout"}'
        state = self.run_events(
            raw(1.0, "created", "gpt-6.3-astra"),
            raw(1.0, "in_progress"),
            raw(1.1, "output_item.added", "function_call create_agent"),
            raw(1.2, "function_call_arguments.done", asked),
            raw(5.0, "created", "gpt-6.3-astra"),
            raw(5.0, "in_progress"),
            raw(7.0, "output_item.added", "message assistant final_answer"),
            raw(7.0, "content_part.added", "output_text"),
            raw(8.0, "output_text.done", "text=Scout is idle."),
            raw(8.0, "content_part.done", "output_text"),
            raw(8.0, "output_item.done", "message assistant final_answer"),
            raw(19.0, "created"),  # a run recorded before details were logged
            raw(19.0, "in_progress"),
            raw(29.0, "failed"),  # anything else still shows
        )
        self.assertEqual(state.counts["raw response.in_progress"], 3)
        state = state.snapshot()
        rows = [r["text"] for r in state["stream"] if r["kind"] == "raw"]
        self.assertEqual(
            rows,
            [
                "created: gpt-6.3-astra",
                "created: gpt-6.3-astra\ntext: Scout is idle.",
                "created",
                "failed",
            ],
        )

    def test_brief(self):
        self.assertEqual(brief('{"name":"scout","directory":null}'), "name=scout")
        self.assertEqual(brief({"agents": [1, 2]}), "agents=2 items")
        self.assertTrue(brief("x" * 500, 20).endswith("…"))


if __name__ == "__main__":
    unittest.main()
