"""启动小票训练台的本地浏览器界面。

用法：python3 run_gui.py [port]
启动后在浏览器打开 http://127.0.0.1:8765/
"""

import sys

from receipt_trainer.webapp import run_server


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    server = run_server(port=port)
    host, port = server.server_address
    print(f"小票训练台已启动：浏览器打开 http://{host}:{port}/ （Ctrl+C 退出）")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
