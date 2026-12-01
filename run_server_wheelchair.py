"""Wheelchair voice-command server. Separate from run_server.py / run_server_openai.py:
own port (8020), own config (config_wheelchair.yaml) and own saved UI state.

    python run_server_wheelchair.py [--config config_wheelchair.yaml] [--port 8020] [--ssl]
"""
from tsasr.wheelchair.server import main

if __name__ == "__main__":
    main()
