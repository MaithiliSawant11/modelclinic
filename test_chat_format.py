"""Regression examples from the notebook audit conversation."""
import ast
import unittest

from chat_format import blocks, finish_answer, format_answer

FLAT = ("X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, "
        "random_state=42, stratify=y)    scaler = StandardScaler()    "
        "X_train = scaler.fit_transform(X_train)    X_test  = scaler.transform(X_test)")
TABLE = ("| What the audit says | Why it matters |\n"
         "| --- | --- |\n"
         "| **Cell 5** | The scaler learned from test rows. |\n"
         "| **Cell 4** | Repeated data. |")
OLD_NOTE = ("\n\n**Audit note:** Treat the score cautiously until the possible data "
            "leakage and matching records have been reviewed.")
REPORT = {"dataset":{"test_rows_with_train_feature_match":267}, "notebook":{"findings":[{}]}}


class FormatTests(unittest.TestCase):
    def test_former_wine_reply(self):
        text = ("The score looks inflated.\n\n" + TABLE + "\n\n`" + FLAT
                + "`\n\nThe accuracy will likely drop." + OLD_NOTE)
        parts = list(blocks(text))
        self.assertEqual([kind for kind,_ in parts], ["markdown","markdown","python","markdown"])
        self.assertEqual(parts[1][1], TABLE)
        self.assertEqual(len(ast.parse(parts[2][1]).body),4)
        self.assertEqual(len(parts[2][1].splitlines()),4)
        self.assertEqual(parts[-1][1], "The accuracy may change.")
        self.assertEqual(format_answer(format_answer(text)), format_answer(text))

    def test_python_indent_strings_and_citations(self):
        sample = 'if valid:\n    print("accuracy will drop [Audit]")\n    run(x=1, y=2)'
        reply = "Try `fit_transform`. [Audit]\n\n```python\n"+sample+"\n```"
        self.assertEqual(list(blocks(reply)),[("markdown","Try `fit_transform`."), ("python",sample)])
        self.assertEqual(format_answer('`x = "accuracy will drop"`'), '`x = "accuracy will drop"`')

    def test_flat_fence_and_semicolons(self):
        for source in (FLAT, 'a = 1; b = 2', 'a = "s = 2"  b = f(x=2)'):
            kind, result = next(blocks("```py\n"+source+"\n```"))
            self.assertEqual(kind,"python")
            self.assertIn("\n",result)
            ast.parse(result)

    def test_risks_only_once(self):
        text = "Your score may be inflated by leakage."
        self.assertEqual(finish_answer(text,REPORT,scores=True),text)
        self.assertEqual(format_answer(text+OLD_NOTE), text)
        self.assertIn("Before trusting",finish_answer("Your score is 100%.",REPORT,scores=True))
        clean = {"dataset":{"test_rows_with_train_feature_match":0},"notebook":{"findings":[]}}
        self.assertEqual(finish_answer("No match.",clean,scores=True),"No match.")

    def test_train_only_repair(self):
        text = "Split first and fit the scaler on training data only."
        self.assertEqual(finish_answer(text,REPORT,repair=True), text)
        self.assertIn("Fit preprocessing only",finish_answer("Split first.", REPORT, repair=True))

    def test_uncertain_direction(self):
        for future in ("will drop","will definitely decrease","will be lower","is likely to fall","will improve"):
            self.assertEqual(format_answer("Accuracy "+future+"."),"Accuracy may change.")
        self.assertEqual(format_answer("Accuracy dropped in the last run."),"Accuracy dropped in the last run.")

    def test_wide_table_own_widget(self):
        table = "|A|B|C|D|E|\n|:---|---:|---|---|---|\n|x|a|b|c|d|"
        self.assertEqual(list(blocks("Before\n\n"+table+"\n\nAfter")),
                         [("markdown","Before"),("markdown",table),("markdown","After")])
