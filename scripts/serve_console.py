"""Launch the local Harness console: python scripts/serve_console.py."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    import uvicorn
    from aegis_agent.service import create_app
    parser = argparse.ArgumentParser(description='Local Harness console')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8010)
    parser.add_argument('--db', default=str(ROOT / 'data' / 'harness-8010.db'))
    args = parser.parse_args()
    app = create_app(db_path=args.db, console_runtime=True)

    @app.get('/health', include_in_schema=False)
    def health():
        return {'status': 'ok', 'service': 'aegis-agent'}

    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
