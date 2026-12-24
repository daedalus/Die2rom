"""Collect die photos from the public sites used here, within each site's robots.txt.

One request at a time per host, with a pause between them. A URL that robots.txt
forbids is never requested, and a host that refuses the crawler is left alone.
Uses only the standard library, so this file also runs alone on another machine.
"""
import argparse
import csv
import hashlib
import http.client
import re
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import quote, unquote, urldefrag, urljoin, urlsplit

NAME = "die-photo-crawler"      # the name robots.txt rules are looked up under
VERSION = "1.0"
DELAY = 3.0                     # seconds between requests to one host
MIN_DELAY = 1.0                 # --delay cannot go below this
MAX_CRAWL_DELAY = 120.0         # a site asking for a longer pause is skipped
MAX_WAIT = 600.0                # longest Retry-After that is waited for, in seconds
LONG_WAIT = 30.0                # waits from this many seconds on are announced
RETRIES = 2                     # further tries after 429, 5xx or a lost connection
REFUSALS = 3                    # refusals in a row after which a host is left alone
REFUSED = (401, 403, 429, 451)  # answers that mean the site does not want this
LOST = (OSError, http.client.HTTPException)
REDIRECTS = (301, 302, 303, 307, 308)
MAX_HOPS = 5                    # redirects followed for one URL
TIMEOUT = 60                    # seconds without data before a request is given up
ROBOTS_AGE = 24 * 3600          # robots.txt is read again after this many seconds
ROBOTS_LIMIT = 500 * 1024       # bytes of robots.txt that are read, as RFC 9309 asks
PAGE_LIMIT = 20 * 1024 * 1024   # bytes of a page that are read
CHUNK = 1 << 16
MIN_KB = 200                    # smaller images are thumbnails or logos
MAX_MB = 500                    # larger images are skipped
NAME_LIMIT = 150                # characters kept of one file or folder name
IMAGE = r"\.(?:jpe?g|png|tiff?)"
IMAGE_TYPES = ("image/", "application/octet-stream", "binary/octet-stream")
DONE = "in the ledger"          # why photos processed before are left out
FIELDS = ("file", "url", "page", "bytes", "sha1", "fetched_utc")
_BLOG_IMAGE = (r"https?://(?:blogger\.googleusercontent\.com|\d\.bp\.blogspot\.com)/"
               r".*(?:/s\d{4}[^/]*/|=s\d{4})")

# Per site: where to start, which pages to read, and which images to keep. Patterns
# must match a whole URL. "note" says what the site's rules leave out.
SITES = {
    "1801bm1": {
        "start": ["http://www.1801bm1.com/files/retro/"],
        "pages": r"http://www\.1801bm1\.com/files/retro/(?:[\w.-]+/)*",
        "images": r"http://www\.1801bm1\.com/files/retro/.*" + IMAGE,
        "note": "Soviet processors; many photos are over 50 MB"},
    "archive": {
        "start": ["https://archive.org/download/wiki-siliconpr0n.org_archive-20250103/"
                  "siliconpr0n.org_archive-20250103-media.7z/"],
        "pages": r"https://\w+\.us\.archive\.org/view_archive\.php\?archive=.*siliconpr0n.*-media\.7z",
        "images": (r"https://(?:archive\.org/download/wiki-siliconpr0n|\w+\.us\.archive\.org/)"
                   r".*siliconpr0n.*" + IMAGE),
        "note": "Internet Archive copy of siliconpr0n.org, about 6400 files"},
    "caps0ff": {
        "start": ["https://caps0ff.blogspot.com/sitemap.xml"],
        "pages": r"https://caps0ff\.blogspot\.com/\d{4}/\d\d/[^?]*\.html",
        "images": _BLOG_IMAGE + ".*"},
    "commons": {
        "start": ["https://commons.wikimedia.org/wiki/Category:Integrated_circuit_dies"],
        "pages": (r"https://commons\.wikimedia\.org/wiki/(?:Category:[^?]*_dies(?:_[^?]*)?"
                  r"|File:[^?]*(?i:" + IMAGE + "))"),
        "images": r"https://upload\.wikimedia\.org/wikipedia/commons/\w/\w\w/[^/]*" + IMAGE,
        "note": "Wikimedia asks crawlers for --contact; long categories give only their first 200 files"},
    "happytrees": {
        "start": ["https://happytrees.org/dieshots/Category:Manufacturers"],
        "pages": r"https://happytrees\.org/dieshots/(?:Category:|File:)?[^:?]*",
        "images": r"https://happytrees\.org/.*/images/(?!thumb/).*" + IMAGE,
        "note": "CPU Graveyard; robots.txt forbids /sites/, where the photos are, so this only "
                "lists them in skipped.csv"},
    "neviksti": {
        "start": ["https://www.neviksti.com/CIC/"],
        "pages": r"https://www\.neviksti\.com/CIC/(?:[\w.-]+/)*",
        "images": r"https://www\.neviksti\.com/CIC/.*" + IMAGE},
    "pmonta": {
        "start": ["http://www.pmonta.com/calculators/"],
        "pages": r"http://www\.pmonta\.com/calculators/(?:[\w.-]+/)*(?:[\w.-]+\.html)?",
        "images": r"http://www\.pmonta\.com/calculators/.*" + IMAGE},
    "righto": {
        "start": ["http://www.righto.com/sitemap.xml"],
        "pages": r"https?://www\.righto\.com/\d{4}/\d\d/[^?]*\.html",
        "images": r"https://static\.righto\.com/images/.*(?<!-w\d00)" + IMAGE + "|" + _BLOG_IMAGE + ".*"},
    "seanriddle": {
        "start": ["https://www.seanriddle.com/decap.html"],
        "pages": r"https?://(?:www\.)?seanriddle\.com/[\w-]+(?:\.html)?",
        "images": r"https?://(?:www\.)?seanriddle\.com/.*" + IMAGE},
    "seanriddledecap": {
        "start": ["https://seanriddledecap.blogspot.com/sitemap.xml"],
        "pages": r"https://seanriddledecap\.blogspot\.com/\d{4}/\d\d/[^?]*\.html",
        "images": _BLOG_IMAGE + ".*"},
    "siliconpr0n": {
        "start": ["https://siliconpr0n.org/map/"],
        "pages": r"https://siliconpr0n\.org/map/(?:[\w.-]+/)*",
        "images": r"https://siliconpr0n\.org/map/.*" + IMAGE,
        "note": "often refuses programs, and is then left alone; use archive instead"},
    "visual6502": {
        "start": ["http://www.visual6502.org/images/"],
        "pages": r"http://www\.visual6502\.org/images/(?:pages/)?(?:[\w.-]+\.html)?",
        "images": r"http://www\.visual6502\.org/images/.*" + IMAGE,
        "note": "at times shows programs a bot check, and is then left alone"},
    "zeptobars": {
        "start": ["https://zeptobars.com/en/"],
        "pages": r"https://zeptobars\.com/en/(?:\?p=\d+|read/[^?]+)",
        "images": r"https://s\.zeptobars\.com/.*" + IMAGE,
        "note": "robots.txt forbids image names that start with s, i, temp, files, admin or home"},
}


class Refused(Exception):
    """The site does not want this request, or its rules cannot be read."""


class Failed(Exception):
    """One URL could not be fetched."""


def _rule_matches(rule, path):
    """Whether a robots.txt path matches; * is anything and a final $ is the end."""
    first, *rest = [unquote(part) for part in rule.removesuffix("$").split("*")]
    if not path.startswith(first):
        return False
    at, last = len(first), rest.pop() if rest else None
    for part in rest:
        at = path.find(part, at)
        if at < 0:
            return False
        at += len(part)
    if not rule.endswith("$"):
        return last is None or path.find(last, at) >= 0
    return at == len(path) if last is None else path[at:].endswith(last)


def parse_robots(text, name=NAME):
    """Return ([(allowed, path)], crawl delay) of the rules for this crawler.

    Rules for its own name win over those for *, as RFC 9309 says.
    """
    groups, agents, in_rules = {}, [], False
    for line in text.lstrip("\ufeff").splitlines():
        key, colon, value = line.split("#", 1)[0].partition(":")
        key, value = key.strip().lower(), value.strip()
        if not colon:
            continue
        if key == "user-agent":
            if in_rules:
                agents, in_rules = [], False
            # Some sites list several names on one line.
            agents += value.lower().split() or [""]
            for agent in agents:
                groups.setdefault(agent, ([], []))
        elif key in ("allow", "disallow", "crawl-delay"):
            in_rules = True
            for agent in agents:
                groups[agent][key == "crawl-delay"].append((key, value))
    rules, delays = groups.get(name.lower()) or groups.get("*") or ([], [])
    found = [(key == "allow", path) for key, path in rules if path]
    waits = [float(value) for _, value in delays if re.fullmatch(r"\d+(\.\d+)?", value)]
    return found, max(waits, default=0.0)


def is_allowed(rules, url):
    """The longest matching rule decides; on a tie, allow. No match means allowed."""
    parts = urlsplit(url)
    path = unquote(parts.path or "/") + (f"?{unquote(parts.query)}" if parts.query else "")
    hits = [(len(rule), allow) for allow, rule in rules if _rule_matches(rule, path)]
    return max(hits)[1] if hits else True


def retry_after(value, now):
    """Seconds asked for by a Retry-After header, given as a number or a date."""
    if not value:
        return None
    if value.strip().isdigit():
        return float(value)
    try:
        return max(0.0, parsedate_to_datetime(value).timestamp() - now)
    except (TypeError, ValueError):
        return None


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.found, self.base, self.nofollow = [], None, False

    def handle_starttag(self, tag, attrs):
        attrs = {key: value or "" for key, value in attrs}
        if tag == "base" and attrs.get("href"):
            self.base = attrs["href"]
        elif tag == "meta" and attrs.get("name", "").lower() in ("robots", NAME):
            self.nofollow |= bool(re.search(r"nofollow|none", attrs.get("content", ""), re.I))
        elif tag == "a" and "nofollow" not in attrs.get("rel", "").lower():
            self.found.append(attrs.get("href", ""))
        elif tag == "img":
            self.found.append(attrs.get("src", ""))


def _clean_url(url):
    """Drop the fragment and tracking, and quote what may not stand in a request line."""
    url = re.sub(r"(?<=[?&])utm_\w+=[^&]*(?:&|$)", "", urldefrag(url)[0])
    return quote(url.rstrip("?&"), safe="%/:=&?~#+!$,;'@()*[]")


def page_links(text, url):
    """Every link and image address on a page or sitemap, in order, without repeats."""
    if text.lstrip()[:200].startswith("<?xml") or "<urlset" in text[:500]:
        found, base = re.findall(r"<loc>\s*([^<\s]+)", text), url
        found = [address.replace("&amp;", "&") for address in found]
    else:
        parser = _Links()
        parser.feed(text)
        if parser.nofollow:
            return []
        found, base = parser.found, urljoin(url, parser.base or "")
    links = []
    for address in found:
        try:
            link = _clean_url(urljoin(base, address.strip()))
            if urlsplit(link).scheme in ("http", "https"):
                links.append(link)
        except ValueError:        # a malformed address, such as an unclosed [
            continue
    return list(dict.fromkeys(links))


def file_path(url):
    """A relative path for a URL that cannot leave the output folder."""
    parts = urlsplit(url)
    names = [parts.netloc, *unquote(parts.path).split("/")]
    if parts.query:
        names[-1] += "_" + unquote(parts.query)
    names = [re.sub(r"[^\w.()+=,-]+", "_", name) for name in names]
    names = [name for name in names if name.strip(".")]
    tail = Path(names[-1]).suffix[:10]
    # A long name is cut, and told from others cut alike by a hash.
    for i, name in enumerate(names):
        if len(name) > NAME_LIMIT:
            mark = hashlib.sha1(url.encode()).hexdigest()[:8]
            names[i] = f"{name[:NAME_LIMIT - 20]}_{mark}{tail if i == len(names) - 1 else ''}"
    return Path(*names)


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None


def open_url(url, agent):
    """One request, no redirects followed. Returns (status, headers, readable body)."""
    request = urllib.request.Request(url, headers={"User-Agent": agent, "Accept": "*/*"})
    try:
        answer = urllib.request.build_opener(_NoRedirect).open(request, timeout=TIMEOUT)
    except urllib.error.HTTPError as error:
        answer = error
    return answer.status, answer.headers, answer


class _Host:
    def __init__(self):
        self.lock = threading.RLock()
        self.next_time, self.robots_time = 0.0, None
        self.rules, self.delay, self.refusals, self.closed = [], 0.0, 0, None


class Fetcher:
    """Fetches URLs politely; shared by all sites, because sites share image hosts."""

    def __init__(self, out_dir, delay=DELAY, contact=None, get=open_url,
                 sleep=time.sleep, clock=time.time, say=print):
        self.out_dir, self.delay = Path(out_dir), max(MIN_DELAY, delay)
        self.agent = f"{NAME}/{VERSION}" + (f" ({contact})" if contact else "")
        self.get, self.sleep, self.clock, self.say = get, sleep, clock, say
        self.hosts, self.lock = {}, threading.Lock()

    def _host(self, url):
        parts = urlsplit(url)
        with self.lock:
            return self.hosts.setdefault((parts.scheme, parts.netloc), _Host())

    def _request(self, host, url):
        """One polite request, tried again after a pause if the server is busy."""
        for attempt in range(RETRIES + 1):
            self.sleep(max(0.0, host.next_time - self.clock()))
            wait = None
            try:
                status, headers, body = self.get(url, self.agent)
                if status != 429 and status < 500:
                    return status, headers, body
                wait = retry_after(headers.get("Retry-After"), self.clock())
                body.close()
                problem = f"HTTP {status}"
            except LOST as error:
                status, headers, body, problem = 0, {}, None, str(error)
            finally:
                host.next_time = self.clock() + max(self.delay, host.delay)
            if wait is not None and wait > MAX_WAIT:
                raise Refused(f"asked to wait {wait:.0f} s")
            pause = wait if wait is not None else self.delay * 4 ** (attempt + 1)
            host.next_time = max(host.next_time, self.clock() + pause)
            if attempt < RETRIES and pause >= LONG_WAIT:
                self.say(f"{urlsplit(url).netloc}: {problem}, waiting {pause:.0f} s")
        if status == 429:
            raise Refused("HTTP 429, too many requests")
        raise Failed(problem)

    def _read_robots(self, host, url):
        """Load a host's rules. Rules that cannot be read forbid everything."""
        if host.robots_time is not None and self.clock() - host.robots_time < ROBOTS_AGE:
            return
        parts = urlsplit(url)
        address = f"{parts.scheme}://{parts.netloc}/robots.txt"
        host.rules, host.delay = [], 0.0
        for _ in range(MAX_HOPS):
            try:
                status, headers, body = self._request(host, address)
                with body:
                    text = body.read(ROBOTS_LIMIT).decode("utf-8", "replace")
            except (Failed, Refused, *LOST) as error:
                raise Refused(f"robots.txt cannot be read: {error}") from error
            if status not in REDIRECTS:
                break
            address = urljoin(address, headers.get("Location") or "")
            if urlsplit(address).scheme not in ("http", "https"):
                raise Refused("robots.txt redirects to an address that is not a web page")
        if status in REFUSED or status in REDIRECTS:
            raise Refused(f"robots.txt cannot be read: HTTP {status}")
        if status == 200:
            # A page in place of the rules is a bot check or an error, not permission.
            if text.lstrip("\ufeff \r\n\t")[:1] == "<":
                raise Refused("robots.txt is a web page, so its rules are not known")
            host.rules, host.delay = parse_robots(text)
            folder = self.out_dir / "robots"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"{file_path(address).parts[0]}.txt").write_text(text, encoding="utf-8")
        if host.delay > MAX_CRAWL_DELAY:
            raise Refused(f"robots.txt asks for {host.delay:.0f} s between requests")
        host.robots_time = self.clock()

    def permitted(self, url):
        """Whether robots.txt allows this URL; raises Refused if the host is closed to us."""
        host = self._host(url)
        with host.lock:
            if host.closed:
                raise Refused(host.closed)
            try:
                self._read_robots(host, url)
            except Refused as error:
                host.closed = str(error)
                raise
            return is_allowed(host.rules, url)

    def fetch(self, url, within, use):
        """Call use(final URL, headers, body) on an answer; every redirect is checked too."""
        for _ in range(MAX_HOPS):
            if not self.permitted(url):
                raise Failed("forbidden by robots.txt")
            host = self._host(url)
            # The lock is held while reading, so a host sees one request at a time.
            with host.lock:
                try:
                    status, headers, body = self._request(host, url)
                except Refused as error:
                    host.closed = str(error)
                    raise
                with body:
                    if status in REFUSED:
                        host.refusals += 1
                        if host.refusals >= REFUSALS:
                            host.closed = f"HTTP {status}, {REFUSALS} times in a row"
                        raise Failed(f"HTTP {status}")
                    host.refusals = 0
                    if status == 200:
                        try:
                            return use(url, headers, body)
                        except LOST as error:
                            raise Failed(f"connection lost: {error}") from error
                        finally:
                            host.next_time = self.clock() + max(self.delay, host.delay)
            if status not in REDIRECTS or not headers.get("Location"):
                raise Failed(f"HTTP {status}")
            url = _clean_url(urljoin(url, headers["Location"]))
            if not within(url):
                raise Failed(f"redirects off the site, to {url}")
        raise Failed("too many redirects")


def ledger_hashes(path):
    """Hashes of the photos in a ledger (see ledger.py). Read here so this file still runs alone."""
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if "sha1" not in (reader.fieldnames or ()):
            raise ValueError(f"not a ledger: {path}")
        return {row["sha1"] for row in reader}


class Crawler:
    """Walks one site's pages and saves the images they link to."""

    def __init__(self, site, out_dir, fetcher, min_kb=MIN_KB, max_mb=MAX_MB,
                 max_pages=None, max_images=None, dry_run=False, match=None, say=print,
                 done=frozenset()):
        config = SITES[site]
        self.site, self.fetcher, self.say = site, fetcher, say
        self.start = config["start"]
        self.pages = re.compile(config["pages"])
        self.images = re.compile(config["images"], re.I)
        self.match = re.compile(match, re.I) if match else None
        self.folder = Path(out_dir) / site
        self.min_bytes, self.max_bytes = min_kb * 1024, max_mb * 1024 ** 2
        self.max_pages, self.max_images, self.dry_run = max_pages, max_images, dry_run
        self.done = done            # hashes of photos processed before
        self.counts = {"pages": 0, "images": 0, "skipped": 0}

    def _within(self, url):
        return url in self.start or bool(self.pages.fullmatch(url) or self.images.fullmatch(url))

    def _record(self, name, fields, row):
        """Add a line to a table at once, so an interrupted run loses nothing."""
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self.folder / name
        fresh = not path.exists()
        with path.open("a", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            if fresh:
                writer.writerow(fields)
            writer.writerow(row)

    def _known(self, name, reason=None):
        path = self.folder / name
        if not path.exists():
            return set()
        with path.open(newline="", encoding="utf-8") as handle:
            return {row["url"] for row in csv.DictReader(handle) if reason in (None, row.get("reason"))}

    def _skip(self, url, page, reason):
        self.counts["skipped"] += 1
        if url not in self.noted:
            self.noted.add(url)
            self._record("skipped.csv", ("url", "page", "reason"), (url, page, reason))

    def _read_page(self, url):
        def use(final, headers, body):
            kind = headers.get("Content-Type", "")
            if not re.search("html|xml", kind):
                raise Failed(f"not a page: {kind}")
            if re.search("nofollow|none", headers.get("X-Robots-Tag") or "", re.I):
                return []
            return page_links(body.read(PAGE_LIMIT).decode("utf-8", "replace"), final)
        return self.fetcher.fetch(url, self._within, use)

    def _save_image(self, url, page):
        def use(final, headers, body):
            kind, size = headers.get("Content-Type", ""), headers.get("Content-Length")
            if not kind.lower().startswith(IMAGE_TYPES):
                raise Failed(f"not an image: {kind}")
            if size and not self.min_bytes <= int(size) <= self.max_bytes:
                raise Failed(f"size {int(size)} bytes")
            path = self.folder / "images" / file_path(url)
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            digest, total = hashlib.sha1(), 0
            try:
                with part.open("wb") as handle:
                    while chunk := body.read(CHUNK):
                        total += len(chunk)
                        if total > self.max_bytes:
                            raise Failed(f"larger than {self.max_bytes} bytes")
                        digest.update(chunk)
                        handle.write(chunk)
                if size and total != int(size):
                    raise Failed(f"cut off after {total} of {size} bytes")
                if total < self.min_bytes:
                    raise Failed(f"size {total} bytes")
                if digest.hexdigest() in self.done:
                    raise Failed(DONE)
                part.replace(path)
            finally:
                part.unlink(missing_ok=True)
            when = datetime.fromtimestamp(self.fetcher.clock(), timezone.utc)
            return (path.relative_to(self.folder).as_posix(), url, page, total,
                    digest.hexdigest(), when.isoformat(timespec="seconds"))
        return self.fetcher.fetch(url, self._within, use)

    def _take_image(self, url, page):
        """Save one image, or note why not. Returns whether it counts."""
        if self.match and not self.match.search(unquote(url)):
            return False
        try:
            if not self.fetcher.permitted(url):
                self._skip(url, page, "forbidden by robots.txt")
                return False
            if self.dry_run:
                self._record("found.csv", ("url", "page"), (url, page))
                return True
            row = self._save_image(url, page)
        except (Failed, Refused) as error:
            self._skip(url, page, str(error))
            return False
        self._record("manifest.csv", FIELDS, row)
        self.say(f"{self.site}: {row[0]} ({row[3] / 1024 ** 2:.1f} MB)")
        return True

    def run(self):
        # Images from an earlier run are kept; pages are read again, because they change.
        seen = self._known("manifest.csv") | (self._known("found.csv") if self.dry_run else set())
        self.noted = self._known("skipped.csv")
        if self.done:
            seen |= self._known("skipped.csv", DONE)
        queue, queued = deque(self.start), set(self.start)
        while queue:
            if self.max_pages is not None and self.counts["pages"] >= self.max_pages:
                break
            page = queue.popleft()
            try:
                links = self._read_page(page)
            except Refused as error:
                self.say(f"{self.site}: stopped, {error}")
                break
            except Failed as error:
                self._skip(page, "", str(error))
                self.say(f"{self.site}: {page}: {error}")
                continue
            self.counts["pages"] += 1
            if page in self.start and not links:
                self.say(f"{self.site}: {page} has no links; the site may be showing a bot check")

            for link in links:
                if self.images.fullmatch(link) and not self.pages.fullmatch(link):
                    if self.max_images is not None and self.counts["images"] >= self.max_images:
                        return self.counts
                    if link not in seen:
                        seen.add(link)
                        self.counts["images"] += self._take_image(link, page)
                elif link not in queued and self.pages.fullmatch(link):
                    queued.add(link)
                    queue.append(link)
        return self.counts


def main():
    p = argparse.ArgumentParser(
        description="Collect die photos from public sites, within their robots.txt")
    p.add_argument("sites", nargs="*", metavar="SITE",
                   help=f"any of: {', '.join(SITES)}; or all")
    p.add_argument("--list", action="store_true", help="describe the sites and stop")
    p.add_argument("--out", type=Path, default=Path("die_photos"), help="output folder")
    p.add_argument("--dry-run", action="store_true",
                   help="read the pages, but only list the images in found.csv")
    p.add_argument("--match", metavar="REGEX", help="only images whose address matches this")
    p.add_argument("--delay", type=float, default=DELAY,
                   help=f"seconds between requests to one host (default {DELAY:g}, at least "
                        f"{MIN_DELAY:g}); a longer Crawl-delay in robots.txt wins")
    p.add_argument("--contact", help="mail address or web page sent to the sites, so they can reach you")
    p.add_argument("--min-kb", type=int, default=MIN_KB, help="skip smaller images")
    p.add_argument("--max-mb", type=int, default=MAX_MB, help="skip larger images")
    p.add_argument("--max-pages", type=int, help="pages to read per site")
    p.add_argument("--max-images", type=int, help="images to save per site")
    p.add_argument("--ledger", type=Path, metavar="FILE",
                   help="photos already processed (CSV with a sha1 column); they are not kept again")
    args = p.parse_args()
    if args.list:
        for name, config in SITES.items():
            print(f"{name:16} {config['start'][0]}\n{'':16} {config.get('note', '')}".rstrip())
        return
    names = list(SITES) if "all" in args.sites else list(dict.fromkeys(args.sites))
    unknown = [name for name in names if name not in SITES]
    if unknown or not names:
        p.error(f"unknown site: {', '.join(unknown)}" if unknown else "name a site, or all")
    if args.contact and not re.fullmatch(r"[\x20-\x7e]+", args.contact):
        p.error("--contact must be plain ASCII text")
    try:
        re.compile(args.match or "")
    except re.error as error:
        p.error(f"--match: {error}")
    try:
        done = ledger_hashes(args.ledger) if args.ledger else frozenset()
    except (OSError, ValueError) as error:
        p.error(f"--ledger: {error}")

    fetcher = Fetcher(args.out, args.delay, args.contact)
    crawlers = [Crawler(name, args.out, fetcher, args.min_kb, args.max_mb, args.max_pages,
                        args.max_images, args.dry_run, args.match, done=done) for name in names]
    # Sites run side by side; the fetcher still keeps to one request at a time per host.
    with ThreadPoolExecutor(len(crawlers)) as pool:
        for crawler, counts in zip(crawlers, pool.map(Crawler.run, crawlers)):
            verb = "found" if args.dry_run else "saved"
            print(f"{crawler.site}: {counts['pages']} pages read, {counts['images']} images {verb}, "
                  f"{counts['skipped']} skipped")


if __name__ == "__main__":
    main()
