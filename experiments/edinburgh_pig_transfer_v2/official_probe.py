"""Check the official archive endpoint without downloading the entire file."""
from urllib.request import Request, urlopen

OFFICIAL = ("https://drive.usercontent.google.com/download?"
            "id=1eJRO6EEtAXsXd-pc1TS-FwgvHjuldRL8&export=download&confirm=t")

if __name__ == "__main__":
    with urlopen(Request(OFFICIAL, headers={"Range": "bytes=0-63"}), timeout=20) as response:
        print(response.status, response.headers.get("Content-Type"),
              response.headers.get("Content-Range"), response.read(2).hex())
