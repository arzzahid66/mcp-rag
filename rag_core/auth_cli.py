"""Create an account / API key without the UI.

    python -m rag_core.auth_cli signup you@example.com
    python -m rag_core.auth_cli create-key you@example.com --label "claude desktop"
    python -m rag_core.auth_cli set-pinecone you@example.com
Passwords and keys are read with getpass (never put them on the command line).
"""
import argparse
import getpass
import sys

from . import auth
from .db import migrate


def main() -> int:
    p = argparse.ArgumentParser(prog="rag-auth")
    sub = p.add_subparsers(dest="cmd", required=True)
    for name in ("signup", "create-key", "set-pinecone"):
        s = sub.add_parser(name)
        s.add_argument("email")
        if name == "create-key":
            s.add_argument("--label", default="cli")
    args = p.parse_args()
    migrate()
    try:
        if args.cmd == "signup":
            u = auth.signup(args.email, getpass.getpass("Password (min 8 chars): "))
            print(f"Created user #{u['id']} {u['email']}")
            return 0
        user = auth.login(args.email, getpass.getpass("Password: "))
        if args.cmd == "create-key":
            print("Your API key (shown ONCE, store it safely):")
            print(auth.create_api_key(user["id"], args.label))
        else:
            auth.save_pinecone_key(user["id"], getpass.getpass("Pinecone API key: "))
            print("Saved (encrypted).")
    except auth.AuthError as e:
        print(f"Error: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
