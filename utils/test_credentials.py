import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from utils.credentials import (
    get_ctpbee_connect_info,
    get_emquant_credentials,
    get_pyctp_config,
    get_tushare_token,
    load_dotenv,
)


class CredentialsTest(unittest.TestCase):
    def test_simnow_defaults_and_alt_userid(self):
        env = {
            "CTP_ENV": "simnow",
            "CTP_SIM_USERID": "sim_primary",
            "CTP_SIM_USERID_ALT": "sim_secondary",
            "CTP_SIM_PASSWORD": "sim_password",
        }
        with patch.dict(os.environ, env, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            primary = get_ctpbee_connect_info()
            self.assertEqual(primary["userid"], "sim_primary")
            self.assertEqual(primary["brokerid"], "9999")
            self.assertEqual(primary["appid"], "simnow_client_test")

            alt = get_ctpbee_connect_info(use_alt_userid=True)
            self.assertEqual(alt["userid"], "sim_secondary")

    def test_live_requires_all_broker_fields(self):
        with patch.dict(
            os.environ,
            {
                "CTP_ENV": "live",
                "CTP_LIVE_USERID": "live_user",
                "CTP_LIVE_PASSWORD": "live_password",
            },
            clear=True,
        ), patch("utils.credentials.load_dotenv"):
            with self.assertRaises(RuntimeError):
                get_ctpbee_connect_info()

        live_env = {
            "CTP_ENV": "live",
            "CTP_LIVE_USERID": "live_user",
            "CTP_LIVE_PASSWORD": "live_password",
            "CTP_LIVE_BROKER_ID": "8000",
            "CTP_LIVE_MD_ADDRESS": "tcp://10.0.0.1:41213",
            "CTP_LIVE_TD_ADDRESS": "tcp://10.0.0.1:41205",
            "CTP_LIVE_APPID": "client_app_1.0",
            "CTP_LIVE_AUTH_CODE": "AUTH123456",
            "CTP_LIVE_PRODUCT_INFO": "prod_client",
        }
        with patch.dict(os.environ, live_env, clear=True), patch(
            "utils.credentials.load_dotenv"
        ):
            cfg = get_pyctp_config()
            self.assertEqual(cfg["investor"], "live_user")
            self.assertEqual(cfg["broker"], "8000")
            self.assertEqual(cfg["front_trade"], "tcp://10.0.0.1:41205")
            self.assertEqual(cfg["front_quote"], "tcp://10.0.0.1:41213")
            self.assertEqual(cfg["appid"], "client_app_1.0")
            self.assertEqual(cfg["auth_code"], "AUTH123456")

    def test_dotenv_does_not_override_existing_env(self):
        with tempfile.TemporaryDirectory() as tmp:
            dotenv_file = Path(tmp) / ".env"
            dotenv_file.write_text(
                "TUSHARE_TOKEN=from_dotenv\nEMQUANT_USERNAME='u1'\nEMQUANT_PASSWORD=\"p1\"\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ, {"TUSHARE_TOKEN": "from_env"}, clear=True
            ):
                load_dotenv(dotenv_file)
                self.assertEqual(get_tushare_token(), "from_env")
                self.assertEqual(get_emquant_credentials(), ("u1", "p1"))


if __name__ == "__main__":
    unittest.main()
