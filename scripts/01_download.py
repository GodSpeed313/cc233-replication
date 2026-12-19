"""Download the one subject-night used in this analysis from OpenNeuro's S3 mirror.

sub-00078 / ses-2 / acq-20170309T0153 was chosen because it holds the most N2+N3 sleep
with the scanner on of any run in ds005127 (96.5 min).

About 8 GB. Nothing here is redistributed; ds005127 is CC BY 4.0
(Picchioni, Duyn & de Zwart, doi:10.18112/openneuro.ds005127.v2.0.3).
"""
import os
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

S3 = "https://s3.amazonaws.com/openneuro.org/"
NS = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
DATA = Path(os.environ.get("CC233_DATA", "data")) / "ds005127"
SUB, SES, ACQ = "sub-00078", "ses-2", "20170309T0153"

# derivatives carry the hard preprocessing: EEG already corrected for MR gradient and
# cardioballistogram artifact, plus sleep staging, motion parameters and physiology.
WANTED = ("/func-complex/", "/eeg_gac_cbc/", "/sleep_scoring_mr/",
          "/afni_proc_motionpars/", "/physio_prepro/")


def list_keys(prefix):
    token = None
    while True:
        url = f"{S3}?list-type=2&prefix={urllib.parse.quote(prefix)}&max-keys=1000"
        if token:
            url += "&continuation-token=" + urllib.parse.quote(token, safe="")
        root = ET.fromstring(urllib.request.urlopen(url, timeout=90).read())
        for c in root.findall("s3:Contents", NS):
            yield c.find("s3:Key", NS).text, int(c.find("s3:Size", NS).text)
        if root.find("s3:IsTruncated", NS).text != "true":
            return
        token = root.find("s3:NextContinuationToken", NS).text


def main():
    keys = [(k, s) for k, s in list_keys("ds005127/") if f"/{SUB}/" in k]
    want = [(k, s) for k, s in keys
            if (ACQ in k and any(w in k for w in WANTED))
            or ("/anat/" in k and f"_{SES}_" in k)]
    total = sum(s for _, s in want)
    print(f"{len(want)} files, {total / 1e9:.2f} GB")

    done = 0
    for key, size in sorted(want, key=lambda kv: kv[1]):
        out = DATA / key.split("ds005127/", 1)[1]
        out.parent.mkdir(parents=True, exist_ok=True)
        if out.exists() and out.stat().st_size == size:
            done += size
            continue
        urllib.request.urlretrieve(S3 + key, out)
        got = out.stat().st_size
        done += got
        flag = "ok" if got == size else f"SIZE MISMATCH, expected {size}"
        print(f"[{done / total * 100:5.1f}%] {got / 1e6:9.1f} MB  {out.name}  {flag}")
    print(f"done -> {DATA}")


if __name__ == "__main__":
    main()
