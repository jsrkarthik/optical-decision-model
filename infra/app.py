#!/usr/bin/env python3
import os

import aws_cdk as cdk

from odm_infra.stacks import (PROJECT_TAG_KEY, PROJECT_TAG_VALUE, ComputeStack, CostStack,
                              StorageStack)

app = cdk.App()
env = cdk.Environment(
    account=os.environ.get("CDK_DEFAULT_ACCOUNT"),
    region=app.node.try_get_context("region") or "us-east-1",
)
# Not stored in the repository: pass -c alert_email=... or set ODM_ALERT_EMAIL.
alert_email = app.node.try_get_context("alert_email") or os.environ.get("ODM_ALERT_EMAIL")

storage = StorageStack(app, "OdmStorage", env=env)
ComputeStack(app, "OdmCompute", bucket=storage.bucket, env=env)
if alert_email:
    CostStack(app, "OdmCost", alert_email=alert_email, env=env)
else:
    # Without an email the budget stack is left out of this synth; an already
    # deployed OdmCost stack is not touched (deploy other stacks with --exclusively).
    print("note: alert_email not set; OdmCost stack not synthesized")

cdk.Tags.of(app).add(PROJECT_TAG_KEY, PROJECT_TAG_VALUE)
app.synth()
