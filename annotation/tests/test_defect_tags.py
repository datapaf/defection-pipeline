from __future__ import annotations

import unittest

from annotation_pipeline.defect_tags import (
    apply_defect_spans,
    DefectSpan,
    DefectTagParseError,
    defect_verbatim,
    filter_defect_fixes,
    format_defect_list_section,
    normalize_defect_explanations,
    parse_defect_spans,
    parse_stored_defect_explanations,
    postprocess_defect_explanations,
    remove_preliminary_spans,
    serialize_defect_explanations,
    strip_defect_tags,
    validate_defect_explanations,
)


class DefectTagFormatTests(unittest.TestCase):
    def test_strip_and_parse_rwrt(self) -> None:
        model_output = "return a + b"
        annotated = "return a <0_RWRT>+</0_RWRT> b"
        self.assertEqual(strip_defect_tags(annotated), model_output)
        spans = parse_defect_spans(annotated, model_output)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].kind, "RWRT")
        self.assertEqual(model_output[spans[0].start : spans[0].end], "+")

    def test_strip_and_parse_insrt(self) -> None:
        model_output = "return x"
        annotated = "return <0_INSRT>x</0_INSRT>"
        spans = parse_defect_spans(annotated, model_output)
        self.assertEqual(spans[0].kind, "INSRT")
        self.assertEqual(model_output[spans[0].start : spans[0].end], "x")

    def test_strip_and_parse_rm(self) -> None:
        model_output = "return a + b"
        annotated = "return a <0_RM>+ </0_RM>b"
        self.assertEqual(strip_defect_tags(annotated), model_output)
        spans = parse_defect_spans(annotated, model_output)
        self.assertEqual(len(spans), 1)
        self.assertEqual(spans[0].kind, "RM")
        self.assertEqual(model_output[spans[0].start : spans[0].end], "+ ")

    def test_global_index_order(self) -> None:
        model_output = "a+b"
        annotated = "a<0_RWRT>+</0_RWRT><1_INSRT>b</1_INSRT>"
        spans = parse_defect_spans(annotated, model_output)
        self.assertEqual([span.global_index for span in spans], [0, 1])

    def test_apply_defect_spans_roundtrip(self) -> None:
        model_output = "return a + b"
        spans = [
            DefectSpan(global_index=0, kind="RWRT", start=9, end=10),
        ]
        annotated = apply_defect_spans(model_output, spans)
        self.assertEqual(parse_defect_spans(annotated, model_output), spans)

    def test_mismatched_closing_tag_raises(self) -> None:
        with self.assertRaises(DefectTagParseError):
            parse_defect_spans("a <0_RWRT>+</1_RWRT> b", "a + b")


class RemovePreliminarySpansTests(unittest.TestCase):
    def test_remove_and_reindex(self) -> None:
        model_output = "return a + b"
        preliminary = "return a <0_RWRT>+</0_RWRT> <1_RWRT>b</1_RWRT>"
        annotated = remove_preliminary_spans(
            model_output=model_output,
            preliminary_sample=preliminary,
            spans_to_remove=[0],
        )
        self.assertEqual(annotated, "return a + <0_RWRT>b</0_RWRT>")
        spans = parse_defect_spans(annotated, model_output)
        self.assertEqual(len(spans), 1)
        self.assertEqual(model_output[spans[0].start : spans[0].end], "b")

    def test_filter_defect_fixes_reindexes_with_survivors(self) -> None:
        model_output = "return a + b"
        preliminary = "return a <0_RWRT>+</0_RWRT> <1_RWRT>b</1_RWRT>"
        preliminary_fixes = {0: "*", 1: "c"}
        filtered = filter_defect_fixes(
            model_output=model_output,
            preliminary_sample=preliminary,
            preliminary_fixes=preliminary_fixes,
            spans_to_remove=[0],
        )
        self.assertEqual(filtered, {0: "c"})

    def test_format_defect_list_section(self) -> None:
        model_output = "return a + b"
        annotated = "return a <0_RWRT>+</0_RWRT> <1_INSRT>b</1_INSRT>"
        section = format_defect_list_section(
            model_output=model_output,
            annotated_sample=annotated,
            defect_fixes={0: "*", 1: "c"},
        )
        self.assertIn("List of defects:", section)
        self.assertIn("- Defect 0", section)
        self.assertIn("Defect type: RWRT", section)
        self.assertIn("Defect verbatim: +", section)
        self.assertIn("Defect fix: *", section)
        self.assertIn("- Defect 1", section)
        self.assertIn("Defect type: INSRT", section)
        self.assertIn("Defect verbatim: b", section)
        self.assertIn("Defect fix: c", section)
        self.assertEqual(defect_verbatim(model_output, parse_defect_spans(annotated, model_output)[0]), "+")

    def test_postprocess_defect_explanations_appends_fix_suffixes(self) -> None:
        model_output = "return x"
        annotated = "return <0_INSRT>x</0_INSRT>"
        explanations = postprocess_defect_explanations(
            model_output=model_output,
            annotated_sample=annotated,
            defect_explanations={0: "Missing `return` statement before `x`."},
            defect_fixes={0: "return"},
        )
        self.assertEqual(
            explanations[0],
            (
                "Missing `return` statement before `x`.\n\n"
                "INSERT here the following code:\n"
                "```\n"
                "return\n"
                "```"
            ),
        )

        model_output = "return a+b"
        annotated = "return a<0_RWRT>+</0_RWRT>b"
        explanations = postprocess_defect_explanations(
            model_output=model_output,
            annotated_sample=annotated,
            defect_explanations={0: "Wrong operator."},
            defect_fixes={0: "*"},
        )
        self.assertEqual(
            explanations[0],
            (
                "Wrong operator.\n\n"
                "REPLACE this code with the following code:\n"
                "```\n"
                "*\n"
                "```"
            ),
        )

        explanations = postprocess_defect_explanations(
            model_output=model_output,
            annotated_sample=annotated,
            defect_explanations={0: "Unneeded operator."},
            defect_fixes={0: ""},
        )
        self.assertEqual(
            explanations[0],
            "Unneeded operator.\n\nREMOVE this code.",
        )

        explanations = postprocess_defect_explanations(
            model_output=model_output,
            annotated_sample=annotated,
            defect_explanations={0: "Missing trailing newline."},
            defect_fixes={0: "\n"},
        )
        self.assertEqual(
            explanations[0],
            (
                "Missing trailing newline.\n\n"
                "REPLACE this code with the following code:\n"
                "```\n"
                "\\n\n"
                "```"
            ),
        )

        explanations = postprocess_defect_explanations(
            model_output="x",
            annotated_sample="x<0_INSRT></0_INSRT>",
            defect_explanations={0: "Missing body."},
            defect_fixes={0: "    pass\n"},
        )
        self.assertEqual(
            explanations[0],
            (
                "Missing body.\n\n"
                "INSERT here the following code:\n"
                "```\n"
                "    pass\\n\n"
                "```"
            ),
        )

    def test_postprocess_defect_explanations_is_idempotent(self) -> None:
        model_output = "return a+b"
        annotated = "return a<0_RWRT>+</0_RWRT>b"
        once = postprocess_defect_explanations(
            model_output=model_output,
            annotated_sample=annotated,
            defect_explanations={0: "Wrong operator."},
            defect_fixes={0: "*"},
        )
        twice = postprocess_defect_explanations(
            model_output=model_output,
            annotated_sample=annotated,
            defect_explanations=once,
            defect_fixes={0: "*"},
        )
        self.assertEqual(once, twice)


class DefectExplanationsTests(unittest.TestCase):
    def test_normalize_integer_keys(self) -> None:
        parsed = normalize_defect_explanations(
            {0: "Wrong operator.", 1: "Missing return."},
            span_count=2,
        )
        self.assertEqual(parsed[0], "Wrong operator.")

    def test_serialize_roundtrip(self) -> None:
        serialized = serialize_defect_explanations({0: "First.", 1: "Second."})
        self.assertEqual(
            parse_stored_defect_explanations(serialized),
            {0: "First.", 1: "Second."},
        )

    def test_validate_keys(self) -> None:
        with self.assertRaises(ValueError):
            validate_defect_explanations({0: "only one"}, 2)


if __name__ == "__main__":
    unittest.main()
