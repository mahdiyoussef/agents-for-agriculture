"""Send the versioned deployment script to a configured EC2 instance and wait for success."""
import argparse
import json
import shlex
import subprocess
from pathlib import Path


def aws(*arguments):
    return subprocess.check_output(["aws", "ssm", *arguments], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("component", choices=("api", "worker"))
    parser.add_argument("instance")
    parser.add_argument("image")
    parser.add_argument("region")
    parser.add_argument("parameter")
    args = parser.parse_args()
    deploy = Path(__file__).with_name("deploy_ec2.sh").read_text()
    arguments = shlex.join([args.component, args.image, args.region, args.parameter])
    payload = json.dumps({"commands": [f"bash -s -- {arguments} <<'AGRICULTURE_DEPLOY'\n{deploy}\nAGRICULTURE_DEPLOY"]})
    command = aws(
        "send-command", "--region", args.region, "--instance-ids", args.instance,
        "--document-name", "AWS-RunShellScript", "--parameters", payload,
        "--query", "Command.CommandId", "--output", "text",
    )
    target = ("--region", args.region, "--command-id", command, "--instance-id", args.instance)
    for _ in range(12):
        try:
            aws("wait", "command-executed", *target)
        except subprocess.CalledProcessError:
            status = aws("get-command-invocation", *target, "--query", "Status", "--output", "text")
            if status in {"Pending", "InProgress", "Delayed"}:
                continue
            if status != "Success":
                raise SystemExit(f"Deployment command {command} reported {status}") from None
        print(f"{args.component} deployment succeeded ({command})")
        return
    raise SystemExit(f"Deployment command {command} did not complete within the wait window")


if __name__ == "__main__":
    main()
