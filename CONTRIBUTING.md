# Contributing

During anonymous review, contributions should use identities and communication
channels permitted by the venue. Run the tests and anonymity audit before every
release:

```bash
python -m unittest discover -s tests -v
python scripts/audit_release.py .
```

Pass each identity token known to the submission team as a separate
`--deny-token` argument. Do not write those tokens into a tracked file.

