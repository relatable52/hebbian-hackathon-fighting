"""No external services, secrets or hardware required."""
import json
import os
import unittest
from unittest.mock import patch

import key_review as review

VIEW = {"head": [146.5, 89], "angle": -10.23, "width": 56, "length": 81,
        "camera": "private-camera", "q": [0]*5, "arm": "private-robot"}


def reply(finding):
    return {"status": "completed", "output": [
        {"type": "reasoning"},
        {"type": "message", "content": [{"type": "output_text",
          "text": json.dumps({"finding": finding})}]}
    ]}


class ReviewTests(unittest.TestCase):
    def test_numeric_input_only(self):
        data = review.payload(VIEW, VIEW, VIEW)
        self.assertEqual(data["model"], "gpt-6.1-terra")
        self.assertEqual(data["reasoning"]["effort"], "xhigh")
        self.assertEqual(data["max_output_tokens"], 384)
        self.assertFalse(data["store"])
        self.assertEqual(json.loads(data["input"]), [[146.5, 89, -10.23, 56, 81]]*3)
        self.assertNotIn("private", json.dumps(data))
        self.assertTrue(data["text"]["format"]["strict"])
        with self.assertRaises(ValueError):
            review.features(VIEW | {"width": "text"})

    def test_only_structured_verdicts(self):
        self.assertEqual(review.parse(reply("consistent")), "consistent")
        for response in [reply("move"), reply("consistent") | {"status": "incomplete"},
                         {"status": "completed", "output": []}]:
            with self.assertRaises(ValueError):
                review.parse(response)

    @patch.dict(os.environ, {"OPENAI_API_KEY": "test-only"})
    @patch("key_review.http.client.HTTPSConnection")
    def test_one_request_no_retry(self, connection):
        for code, finding in [(200, "motion"), (401, "consistent"), (429, "consistent")]:
            connection.reset_mock()
            resp = connection.return_value.getresponse.return_value
            resp.status, resp.read.return_value = code, json.dumps(reply(finding))
            with self.assertRaises(RuntimeError):
                review.review(VIEW, VIEW, VIEW)
            connection.return_value.request.assert_called_once()
            connection.return_value.close.assert_called_once()

    @patch.dict(os.environ, {"OPENAI_API_KEY": ""})
    @patch("key_review.http.client.HTTPSConnection")
    def test_missing_credential(self, connection):
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            review.review(VIEW, VIEW, VIEW)
        connection.assert_not_called()


if __name__ == "__main__":
    unittest.main()
