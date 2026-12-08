#!/usr/bin/env python3
"""Set up and tear down per-card GPU tenancy from one plan file.

A plan lists Organizations, their owners, and the cards each one gets on a
shared cluster. ``apply`` makes the server match it and is safe to re-run:
existing Organizations, users and memberships are reused, and cards already
held are left alone. ``teardown`` removes what a plan created. ``status``
prints the per-Organization usage summary.

Plan, YAML::

    cluster: shared              # name or id of the cluster the cards are on
    default_password: change-me  # for users the plan creates without one
    organizations:
      - name: team-01            # lowercase, letters/digits/hyphens
        display_name: Team 1
        owners:
          - username: alice
            full_name: Alice
            password: s3cret     # optional; default_password otherwise
          - username: bob
        gpus: [gpu-node-1:cuda:0, gpu-node-1:cuda:1]
        workers: [npu-node-1]    # every card of these workers
        whole_card: true         # false: allocate single dies of multi-die cards

or CSV, one row per owner (``gpus`` and ``workers`` are ``;``-separated and
may be given on any row of the Organization; an optional ``whole_card``
column takes true/false)::

    org,display_name,username,full_name,password,gpus,workers
    team-01,Team 1,alice,Alice,,gpu-node-1:cuda:0;gpu-node-1:cuda:1,
    team-01,Team 1,bob,,,,

The script signs in with a platform administrator's username and password:
API keys are bound to their own Organization and cannot act for another
one, which ``teardown`` needs. Use ``--dry-run`` to print the requests that
would change something without sending them.

Examples::

    hack/gpu_tenancy.py --server https://gpustack.example --username admin \\
        apply plan.yaml
    hack/gpu_tenancy.py ... teardown plan.yaml --delete-users
    hack/gpu_tenancy.py ... status
"""

import argparse
import csv
import getpass
import http.cookiejar
import json
import os
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Dict, List, Optional, Set

API = "/v2"


class ApiError(Exception):
    def __init__(self, status: int, message: str, details: Any = None):
        super().__init__(status, message, details)
        self.status = status
        self.message = message
        self.details = details

    def __str__(self) -> str:
        return f"HTTP {self.status}: {self.message}"


class Client:
    def __init__(self, server: str, insecure: bool, dry_run: bool):
        self.server = server.rstrip("/")
        self.dry_run = dry_run
        self._secrets: Set[str] = set()
        context = ssl._create_unverified_context() if insecure else None
        self.opener = urllib.request.build_opener(
            urllib.request.HTTPCookieProcessor(http.cookiejar.CookieJar()),
            urllib.request.HTTPSHandler(context=context),
        )

    def login(self, username: str, password: str) -> None:
        body = urllib.parse.urlencode({"username": username, "password": password})
        self._send("POST", "/auth/login", body.encode(), form=True)

    def request(
        self,
        method: str,
        path: str,
        body: Any = None,
        *,
        org: Optional[int] = None,
        params: Optional[Dict[str, Any]] = None,
    ) -> Any:
        if params:
            path += "?" + urllib.parse.urlencode(
                {k: v for k, v in params.items() if v is not None}
            )
        if isinstance(body, dict) and body.get("password"):
            self._secrets.add(body["password"])
        if self.dry_run and method != "GET":
            shown = (
                {**body, "password": "***"}
                if isinstance(body, dict) and "password" in body
                else body or {}
            )
            print(f"  [dry-run] {method} {API}{path} {json.dumps(shown)}")
            return {}
        data = json.dumps(body).encode() if body is not None else None
        return self._send(method, API + path, data, org=org)

    def _redact(self, text: str) -> str:
        # Validation errors echo the rejected input, passwords included.
        for secret in self._secrets:
            text = text.replace(secret, "***")
        return text

    def _send(self, method, path, data, *, form=False, org=None):
        req = urllib.request.Request(self.server + path, data=data, method=method)
        req.add_header(
            "Content-Type",
            "application/x-www-form-urlencoded" if form else "application/json",
        )
        if org is not None:
            req.add_header("X-Organization-Id", str(org))
        try:
            with self.opener.open(req, timeout=60) as resp:
                raw = resp.read()
        except urllib.error.HTTPError as e:
            raw = e.read()
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {"message": raw.decode(errors="replace")}
            raise ApiError(
                e.code,
                self._redact(str(payload.get("message", ""))),
                payload.get("details"),
            )
        return json.loads(raw) if raw else None

    def list_all(self, path: str, **kwargs) -> List[Dict[str, Any]]:
        items, page = [], 1
        params = dict(kwargs.pop("params", None) or {})
        while True:
            params.update(page=page, perPage=100)
            result = self.request("GET", path, params=params, **kwargs)
            items.extend(result.get("items", []))
            if page >= result.get("pagination", {}).get("totalPage", 1):
                return items
            page += 1


# --- plan ---------------------------------------------------------------


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "no", "0", "")
    return bool(value)


def _split(value: Optional[str]) -> List[str]:
    return [v.strip() for v in (value or "").split(";") if v.strip()]


def load_plan(path: str) -> Dict[str, Any]:
    if path.lower().endswith(".csv"):
        orgs: Dict[str, Dict[str, Any]] = {}
        with open(path, newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                name = (row.get("org") or "").strip()
                if not name:
                    continue
                org = orgs.setdefault(
                    name, {"name": name, "owners": [], "gpus": [], "workers": []}
                )
                if row.get("display_name"):
                    org["display_name"] = row["display_name"].strip()
                if (row.get("whole_card") or "").strip():
                    org["whole_card"] = row["whole_card"].strip()
                if (row.get("username") or "").strip():
                    org["owners"].append(
                        {
                            k: row[k].strip()
                            for k in ("username", "full_name", "password")
                            if (row.get(k) or "").strip()
                        }
                    )
                org["gpus"] += _split(row.get("gpus"))
                org["workers"] += _split(row.get("workers"))
        return {"organizations": list(orgs.values())}
    try:
        import yaml
    except ImportError:
        sys.exit("YAML plans need PyYAML (pip install pyyaml), or use a CSV plan")
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def validate_plan(plan: Dict[str, Any]) -> None:
    seen_cards: Dict[str, str] = {}
    names = set()
    for org in plan.get("organizations") or []:
        name = org.get("name")
        if not name:
            sys.exit("Every organization needs a name")
        if name in names:
            sys.exit(f"Organization {name} is listed twice")
        names.add(name)
        for gpu in org.get("gpus") or []:
            if seen_cards.setdefault(gpu, name) != name:
                sys.exit(f"GPU {gpu} is planned for {seen_cards[gpu]} and {name}")
        for worker in org.get("workers") or []:
            key = f"worker:{worker}"
            if seen_cards.setdefault(key, name) != name:
                sys.exit(f"Worker {worker} is planned for {seen_cards[key]} and {name}")


# --- lookups ------------------------------------------------------------


def find_cluster(client: Client, ref: Any) -> Dict[str, Any]:
    clusters = client.list_all("/clusters")
    for c in clusters:
        if str(c["id"]) == str(ref) or c["name"] == str(ref):
            return c
    sys.exit(f"Cluster {ref} not found")


def orgs_by_name(client: Client) -> Dict[str, Dict[str, Any]]:
    return {o["name"]: o for o in client.list_all("/organizations")}


def users_by_name(client: Client) -> Dict[str, Dict[str, Any]]:
    return {u["username"]: u for u in client.list_all("/users")}


# --- apply --------------------------------------------------------------


def _ensure_org(client: Client, orgs: Dict[str, Any], spec: Dict[str, Any]):
    name = spec["name"]
    if name not in orgs:
        print(f"+ organization {name}")
        orgs[name] = client.request(
            "POST",
            "/organizations",
            {"name": name, "display_name": spec.get("display_name")},
        )
    return orgs[name].get("id")


def _ensure_user(
    client: Client,
    users: Dict[str, Any],
    owner: Dict[str, Any],
    default_password: Optional[str],
) -> Optional[int]:
    username = owner["username"]
    if username not in users:
        password = owner.get("password") or default_password
        if not password:
            sys.exit(
                f"User {username} does not exist and the plan gives no "
                "password or default_password"
            )
        print(f"+ user {username}")
        users[username] = client.request(
            "POST",
            "/users",
            {
                "username": username,
                "full_name": owner.get("full_name"),
                "password": password,
            },
        )
    return users[username].get("id")


def _ensure_owners(
    client: Client, name: str, org_id: Optional[int], owner_ids: List[int]
) -> None:
    """Make every listed user an owner of the Organization."""
    if not owner_ids or org_id is None:
        return
    members = {
        m["principal_id"]: m
        for m in client.request("GET", f"/organizations/{org_id}/members")
    }
    new = [i for i in owner_ids if i not in members]
    if new:
        print(f"+ {len(new)} owner(s) of {name}")
        client.request(
            "POST",
            f"/organizations/{org_id}/members",
            {"principal_ids": new, "role": "owner"},
        )
    for principal_id in owner_ids:
        if principal_id in members and members[principal_id]["role"] != "owner":
            print(f"~ promote member {principal_id} of {name} to owner")
            client.request(
                "PUT",
                f"/organizations/{org_id}/members/{principal_id}",
                {"role": "owner"},
            )


def _allocation_item(
    spec: Dict[str, Any],
    org_id: Optional[int],
    cluster: Optional[Dict[str, Any]],
    workers: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    gpu_ids = list(spec.get("gpus") or [])
    worker_names = list(spec.get("workers") or [])
    if not gpu_ids and not worker_names:
        return None
    if cluster is None:
        sys.exit(f"Organization {spec['name']} lists cards but the plan has no cluster")
    missing = [w for w in worker_names if w not in workers]
    if missing:
        sys.exit(f"Workers {missing} not found in cluster {cluster['name']}")
    return {
        # An Organization only created in a dry run has no id yet.
        "organization_id": org_id if org_id is not None else 0,
        "cluster_id": cluster["id"],
        "gpu_ids": gpu_ids,
        "worker_ids": [workers[w]["id"] for w in worker_names],
        "whole_card": _flag(spec.get("whole_card", True)),
    }


def _assign(client: Client, items: List[Dict[str, Any]], force: bool) -> int:
    print(f"= assigning cards to {len(items)} organization(s)")
    try:
        result = client.request(
            "POST", "/gpu-allocations/assign-batch", {"items": items, "force": force}
        )
    except ApiError as e:
        print(f"! {e}", file=sys.stderr)
        for c in (e.details or {}).get("conflicts", []):
            print(f"  {c['gpu_id']}: {c['reason']}", file=sys.stderr)
        return 1
    if result:
        print(f"  allocated {result['allocated']}, already held {result['unchanged']}")
        for w in result.get("warnings", []):
            print(f"  warning: {w}")
        if result.get("deleted_model_instance_ids"):
            print(f"  deleted model instances {result['deleted_model_instance_ids']}")
    return 0


def apply(client: Client, plan: Dict[str, Any], force: bool) -> int:
    validate_plan(plan)
    cluster = find_cluster(client, plan["cluster"]) if plan.get("cluster") else None
    workers = {}
    if cluster:
        workers = {
            w["name"]: w
            for w in client.list_all("/workers", params={"cluster_id": cluster["id"]})
        }
    orgs = orgs_by_name(client)
    users = users_by_name(client)
    items = []
    for spec in plan.get("organizations") or []:
        org_id = _ensure_org(client, orgs, spec)
        owner_ids = [
            _ensure_user(client, users, owner, plan.get("default_password"))
            for owner in spec.get("owners") or []
        ]
        _ensure_owners(
            client, spec["name"], org_id, [i for i in owner_ids if i is not None]
        )
        item = _allocation_item(spec, org_id, cluster, workers)
        if item:
            items.append(item)
    if items and _assign(client, items, force):
        return 1
    print("done")
    return 0


# --- teardown -----------------------------------------------------------

# Org-owned resources that block deleting an Organization, removed in an
# order where nothing still references what is being deleted.
_ORG_RESOURCES = ["/benchmarks", "/model-routes", "/models", "/api-keys"]


def _delete(client: Client, path: str, **kwargs) -> None:
    try:
        client.request("DELETE", path, **kwargs)
    except ApiError as e:
        # Removed meanwhile, e.g. a route deleted along with its model.
        if e.status != 404:
            raise


def _delete_org(client: Client, org_id: int, wait: float) -> None:
    """Delete the Organization once its model instances have stopped.

    Deleting a model returns before its instances are cleaned up, and the
    server refuses to delete an Organization that still owns any.
    """
    deadline = time.monotonic() + wait
    while True:
        try:
            client.request("DELETE", f"/organizations/{org_id}")
            return
        except ApiError as e:
            if e.status != 409 or time.monotonic() >= deadline:
                raise
            time.sleep(3)


def teardown(
    client: Client, plan: Dict[str, Any], delete_users: bool, wait: float
) -> int:
    orgs = orgs_by_name(client)
    users = users_by_name(client) if delete_users else {}
    failed = 0
    for spec in plan.get("organizations") or []:
        name = spec["name"]
        org = orgs.get(name)
        if org is None:
            print(f"= organization {name} does not exist")
        else:
            org_id = org["id"]
            print(f"- organization {name}")
            try:
                client.request(
                    "POST",
                    "/gpu-allocations/reclaim",
                    {"organization_id": org_id, "force": True},
                )
                for path in _ORG_RESOURCES:
                    for item in client.list_all(path, org=org_id):
                        if item.get("owner_principal_id", org_id) != org_id:
                            continue
                        print(f"  - {path[1:]} {item.get('name', item['id'])}")
                        _delete(client, f"{path}/{item['id']}", org=org_id)
                _delete_org(client, org_id, wait)
            except ApiError as e:
                print(f"! {name}: {e}", file=sys.stderr)
                failed += 1
                continue
        for owner in spec.get("owners") or [] if delete_users else []:
            user = users.get(owner["username"])
            if user is None:
                continue
            print(f"- user {owner['username']}")
            try:
                client.request("DELETE", f"/users/{user['id']}")
            except ApiError as e:
                print(f"! user {owner['username']}: {e}", file=sys.stderr)
                failed += 1
    print("done" if not failed else f"{failed} step(s) failed")
    return 1 if failed else 0


# --- status -------------------------------------------------------------


def status(client: Client, cluster_ref: Optional[str]) -> int:
    params = {}
    if cluster_ref:
        params["cluster_id"] = find_cluster(client, cluster_ref)["id"]
    items = client.request("GET", "/gpu-allocations/summary", params=params)["items"]
    header = f"{'organization':<24}{'cluster':>8}{'cards':>7}{'in use':>8}"
    print(header + f"{'instances':>11}{'mem used':>12}{'util %':>8}{'orphaned':>10}")
    for i in items:
        mem = (
            f"{i['memory_used'] / max(i['memory_total'], 1) * 100:.0f}%"
            if i["memory_total"]
            else "-"
        )
        util = (
            f"{i['core_utilization_avg']:.0f}"
            if i["core_utilization_avg"] is not None
            else "-"
        )
        print(
            f"{(i['organization_display_name'] or i['organization_name'] or ''):<24}"
            f"{i['cluster_id']:>8}{i['allocated_cards']:>7}{i['in_use_devices']:>8}"
            f"{i['model_instances']:>11}{mem:>12}{util:>8}{i['orphaned_devices']:>10}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--server", default=os.environ.get("GPUSTACK_SERVER_URL"))
    parser.add_argument("--username", default=os.environ.get("GPUSTACK_USERNAME"))
    parser.add_argument(
        "--password",
        default=os.environ.get("GPUSTACK_PASSWORD"),
        help="prompted for when omitted (or set GPUSTACK_PASSWORD)",
    )
    parser.add_argument("--insecure", action="store_true", help="skip TLS checks")
    parser.add_argument("--dry-run", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)
    p_apply = sub.add_parser("apply", help="create orgs/users and assign cards")
    p_apply.add_argument("plan")
    p_apply.add_argument(
        "--force",
        action="store_true",
        help="delete other owners' instances still running on assigned cards",
    )
    p_down = sub.add_parser("teardown", help="remove what a plan created")
    p_down.add_argument("plan")
    p_down.add_argument("--delete-users", action="store_true")
    p_down.add_argument(
        "--wait",
        type=float,
        default=300,
        help="seconds to wait for model cleanup before giving up on an org",
    )
    p_status = sub.add_parser("status", help="per-organization usage")
    p_status.add_argument("--cluster")
    args = parser.parse_args()

    if not args.server or not args.username:
        parser.error("--server and --username are required")
    client = Client(args.server, args.insecure, args.dry_run)
    try:
        client.login(args.username, args.password or getpass.getpass("Password: "))
        if args.command == "apply":
            return apply(client, load_plan(args.plan), args.force)
        if args.command == "teardown":
            return teardown(client, load_plan(args.plan), args.delete_users, args.wait)
        return status(client, args.cluster)
    except ApiError as e:
        print(f"! {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
