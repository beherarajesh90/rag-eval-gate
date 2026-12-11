# Lanternfish authentication standard

_Fictional document for the access-control demo. Lanternfish Labs does not exist._

## Tokens

Internal APIs accept access tokens from the company identity provider and reject tokens older than 15 minutes. Document code LF-SEC-2254.

## Service accounts

A batch job uses its own service account. It never borrows a person's token.
