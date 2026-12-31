"""Serve one snapshot on a private LAN interface."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address, IPv4Interface
from pathlib import Path
from urllib.parse import urlsplit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("html", type=Path)
    parser.add_argument("--bind", required=True, type=IPv4Interface)
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()
    if not args.bind.network.is_private or args.bind.ip.is_unspecified:
        parser.error("Use a private LAN address with a prefix")
    page = args.html.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if IPv4Address(self.client_address[0]) not in args.bind.network:
                return self.send_error(403)
            if urlsplit(self.path).path != "/":
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(page)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(page)

        do_HEAD = do_GET

    ThreadingHTTPServer((str(args.bind.ip), args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
