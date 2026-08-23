import unittest

from app import app


class AppTestCase(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_options_request_returns_cors_headers(self):
        response = self.client.options(
            '/match',
            headers={'Origin': 'http://localhost:5173'}
        )

        self.assertEqual(response.status_code, 204)
        self.assertEqual(response.headers['Access-Control-Allow-Origin'], 'http://localhost:5173')

    def test_match_request_returns_json(self):
        response = self.client.post(
            '/match',
            json={'cv': 'Python backend developer', 'vaga': 'Desenvolvedor Python'},
            headers={'Origin': 'http://localhost:5173'}
        )

        self.assertEqual(response.status_code, 200)
        self.assertIn('pontuacao_match', response.get_json())
        self.assertEqual(response.headers['Access-Control-Allow-Origin'], 'http://localhost:5173')

    def test_identical_text_returns_high_score(self):
        response = self.client.post(
            '/match',
            json={'cv': 'Python backend developer', 'vaga': 'Python backend developer'},
            headers={'Origin': 'http://localhost:5173'}
        )

        self.assertEqual(response.status_code, 200)
        self.assertGreaterEqual(response.get_json()['pontuacao_match'], 0.8)


if __name__ == '__main__':
    unittest.main()
