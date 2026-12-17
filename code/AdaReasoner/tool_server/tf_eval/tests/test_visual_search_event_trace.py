import unittest

from tool_server.tf_eval.analysis.visual_search_event_trace import (
    aggregate_trace_summaries,
    classify_mode_sequence,
    extract_option_letter,
    stable_image_seed,
    summarize_visual_search_trace,
)


class VisualSearchEventTraceTests(unittest.TestCase):
    def test_six_ordered_routes(self):
        self.assertEqual(classify_mode_sequence([]), "Direct")
        self.assertEqual(classify_mode_sequence(["T", "T"]), "Tool-only")
        self.assertEqual(classify_mode_sequence(["G", "G"]), "Gen-only")
        self.assertEqual(classify_mode_sequence(["T", "G"]), "Tool->Gen")
        self.assertEqual(classify_mode_sequence(["G", "T"]), "Gen->Tool")
        self.assertEqual(
            classify_mode_sequence(["T", "G", "G", "T"]),
            "Multi-switch",
        )

    def test_attempted_and_completed_routes_are_separate(self):
        summary = summarize_visual_search_trace(
            {
                "event_trace": [
                    {
                        "type": "tool_attempt",
                        "tool": "Crop",
                        "parse_success": True,
                        "schema_valid": True,
                    },
                    {"type": "tool_result", "tool": "Crop", "status": "failed"},
                    {"type": "generation_attempt", "seed": 12},
                    {"type": "generation_result", "status": "success"},
                ]
            }
        )
        self.assertEqual(summary["route_attempted"], "Tool->Gen")
        self.assertEqual(summary["route_completed"], "Gen-only")
        self.assertEqual(summary["tool_execution_failures"], 1)

    def test_aggregate_has_zero_filled_route_table(self):
        summary = summarize_visual_search_trace({"event_trace": []})
        aggregate = aggregate_trace_summaries([summary])
        self.assertEqual(aggregate["route_attempted"]["Direct"]["count"], 1)
        self.assertEqual(aggregate["route_attempted"]["Gen->Tool"]["count"], 0)

    def test_offline_option_extraction(self):
        options = {"A": "red cart", "B": "blue cart", "C": "black cart"}
        self.assertEqual(extract_option_letter("<answer>B</answer>"), "B")
        self.assertEqual(extract_option_letter("The answer is C."), "C")
        self.assertEqual(extract_option_letter("I see a red cart", options), "A")
        self.assertEqual(extract_option_letter("A or B"), "Z")
        self.assertEqual(extract_option_letter(None), "Z")

    def test_image_seed_is_stable_and_sample_specific(self):
        first = stable_image_seed("vstar_1", 1, 42)
        self.assertEqual(first, stable_image_seed("vstar_1", 1, 42))
        self.assertNotEqual(first, stable_image_seed("vstar_2", 1, 42))
        self.assertNotEqual(first, stable_image_seed("vstar_1", 2, 42))


if __name__ == "__main__":
    unittest.main()
