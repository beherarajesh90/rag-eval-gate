# Lanternfish deployment standard

_Fictional document for the access-control demo. Lanternfish Labs does not exist._

## Where services run

Every Lanternfish FastAPI service runs behind the shared gateway at `gateway.lanternfish.example`. Teams do not expose Uvicorn directly to the internet. Record the document code LF-DEP-3391 in the release ticket.

## Worker settings

Start production services with four Uvicorn workers and a 30 second graceful shutdown timeout. A service that needs more workers files a capacity request first.
