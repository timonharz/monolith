import unittest

from monolith.phase_safe_multitransaction_formal import READY_SCHEDULES, harness_text


class PhaseSafeMultitransactionHarnessTests(unittest.TestCase):
    def test_clock_and_scoreboard_use_one_phase(self):
        harness = harness_text(READY_SCHEDULES["always_ready"], 11)
        self.assertIn("(* gclk *) reg formal_timestep", harness)
        self.assertIn("always @(posedge formal_timestep) clk <= !clk;", harness)
        self.assertIn("always @(posedge clk) begin", harness)
        self.assertNotIn("always @(negedge clk)", harness)
        self.assertNotIn("output_handshake", harness)

    def test_asserts_reset_flush_latency_order_and_stability(self):
        harness = harness_text(READY_SCHEDULES["periodic_stall"], 11)
        for required in (
            "formal_step == 5",
            "source_index == 1 && total_accepted == 1",
            "formal_step - accepted_at_1 == EXPECTED_LATENCY",
            "formal_step - accepted_at_2 == EXPECTED_LATENCY",
            "c_flat == expected_1",
            "c_flat == expected_2",
            "was_output_stalled",
            "was_input_stalled",
            "assert (!out_valid && !in_valid)",
        ):
            with self.subTest(required=required):
                self.assertIn(required, harness)

    def test_requires_positive_expected_latency(self):
        with self.assertRaises(ValueError):
            harness_text(READY_SCHEDULES["always_ready"], 0)


if __name__ == "__main__":
    unittest.main()
