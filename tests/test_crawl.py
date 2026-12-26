import csv
import hashlib
import io

import pytest

from die2rom import crawl
from die2rom.crawl import (
    MIN_DELAY,
    REFUSALS,
    RETRIES,
    SITES,
    Crawler,
    Fetcher,
    file_path,
    is_allowed,
    page_links,
    parse_robots,
    retry_after,
)

PHOTO = b"\xff\xd8" + bytes(range(256)) * 1200      # 300 KB
HTML, JPEG, TEXT = "text/html", "image/jpeg", "text/plain"


class _Web:
    """A pretend web with its own clock; remembers when each URL was asked for."""

    def __init__(self, pages):
        self.pages, self.now, self.log, self.agents = pages, 0.0, [], set()

    def get(self, url, agent):
        self.log.append((self.now, url))
        self.agents.add(agent)
        answer = self.pages.get(url, (404, {}, b""))
        if isinstance(answer, list):       # a different answer each time
            answer = answer.pop(0) if len(answer) > 1 else answer[0]
        if isinstance(answer, Exception):
            raise answer
        status, headers, body = answer
        return status, headers, io.BytesIO(body)

    def sleep(self, seconds):
        self.now += seconds

    def asked(self, part=""):
        return [url for _, url in self.log if part in url and not url.endswith("robots.txt")]


@pytest.fixture
def site(monkeypatch):
    monkeypatch.setitem(SITES, "test", {
        "start": ["https://dies.test/"],
        "pages": r"https://dies\.test/(?:\w+/)*",
        "images": r"https://(?:dies|img)\.test/.*\.jpg"})
    return "test"


def _page(*links):
    return 200, {"Content-Type": HTML}, "".join(f'<a href="{link}">x</a>' for link in links).encode()


def _photo(data=PHOTO):
    return 200, {"Content-Type": JPEG, "Content-Length": str(len(data))}, data


def _robots(text):
    return 200, {"Content-Type": TEXT}, text.encode()


def _crawl(tmp_path, pages, delay=3, **options):
    web = _Web(pages)
    fetcher = Fetcher(tmp_path, delay, get=web.get, sleep=web.sleep, clock=lambda: web.now)
    crawler = Crawler("test", tmp_path, fetcher, say=lambda text: None, **options)
    return web, crawler.run()


def _rows(tmp_path, name):
    with (tmp_path / "test" / name).open(newline="") as handle:
        return list(csv.DictReader(handle))


def test_saves_photos_with_their_source(tmp_path, site):
    web, counts = _crawl(tmp_path, {
        "https://dies.test/": _page("a/", "logo.gif", "https://elsewhere.test/x.jpg"),
        "https://dies.test/a/": _page("/", "die.jpg", "https://img.test/big.jpg"),
        "https://dies.test/a/die.jpg": _photo(), "https://img.test/big.jpg": _photo()})
    assert counts == {"pages": 2, "images": 2, "skipped": 0}
    assert not web.asked("elsewhere") and not web.asked("logo")
    rows = _rows(tmp_path, "manifest.csv")
    assert [row["url"] for row in rows] == ["https://dies.test/a/die.jpg", "https://img.test/big.jpg"]
    assert rows[0]["page"] == "https://dies.test/a/"
    assert (tmp_path / "test" / rows[0]["file"]).read_bytes() == PHOTO


def test_never_asks_for_what_robots_forbids(tmp_path, site):
    web, counts = _crawl(tmp_path, {
        "https://dies.test/robots.txt": _robots("User-agent: *\nDisallow: /private/\nDisallow: /*raw"),
        "https://dies.test/": _page("private/", "a/", "private/die.jpg", "a/raw.jpg", "a/die.jpg"),
        "https://dies.test/a/": _page(), "https://dies.test/a/die.jpg": _photo()})
    assert counts["images"] == 1
    assert not web.asked("private") and not web.asked("raw")
    assert {row["reason"] for row in _rows(tmp_path, "skipped.csv")} == {"forbidden by robots.txt"}


def test_checks_robots_after_a_redirect(tmp_path, site):
    moved = 302, {"Location": "https://img.test/no/die.jpg"}, b""
    web, counts = _crawl(tmp_path, {
        "https://img.test/robots.txt": _robots("User-agent: *\nDisallow: /no/"),
        "https://dies.test/": _page("die.jpg"), "https://dies.test/die.jpg": moved,
        "https://img.test/no/die.jpg": _photo()})
    assert counts["images"] == 0 and not web.asked("img.test")


def test_a_redirect_cannot_leave_the_site(tmp_path, site):
    web, counts = _crawl(tmp_path, {
        "https://dies.test/": _page("die.jpg"),
        "https://dies.test/die.jpg": (301, {"Location": "http://192.168.0.1/admin.jpg"}, b"")})
    assert counts["images"] == 0 and not web.asked("192.168")


@pytest.mark.parametrize("answer", [
    (403, {}, b""), (503, {}, b""), OSError("no route"),
    (200, {"Content-Type": HTML}, b"<!DOCTYPE html><title>One moment, please...</title>")])
def test_unreadable_rules_forbid_the_site(tmp_path, site, answer):
    web, counts = _crawl(tmp_path, {"https://dies.test/robots.txt": answer, "https://dies.test/": _page()})
    assert counts["pages"] == 0 and web.asked() == []


def test_a_missing_robots_file_allows_the_site(tmp_path, site):
    web, counts = _crawl(tmp_path, {"https://dies.test/": _page()})
    assert counts["pages"] == 1


def test_keeps_the_pause_robots_asks_for(tmp_path, site):
    pages = {"https://dies.test/robots.txt": _robots("User-agent: *\nCrawl-delay: 10"),
             "https://dies.test/": _page("a/", "b/"), "https://dies.test/a/": _page(),
             "https://dies.test/b/": _page()}
    web, _ = _crawl(tmp_path, pages, delay=1)
    times = [when for when, url in web.log if not url.endswith("robots.txt")]
    assert len(times) == 3 and all(b - a >= 10 for a, b in zip(times, times[1:]))


def test_the_pause_cannot_be_switched_off(tmp_path):
    assert Fetcher(tmp_path, delay=0).delay == MIN_DELAY


def test_waits_as_long_as_a_busy_server_asks(tmp_path, site, capsys):
    busy = 429, {"Retry-After": "90"}, b""
    web, counts = _crawl(tmp_path, {"https://dies.test/": [busy, _page()]})
    times = [when for when, url in web.log if url == "https://dies.test/"]
    assert counts["pages"] == 1 and times[1] - times[0] >= 90
    assert "waiting 90 s" in capsys.readouterr().out


def test_leaves_a_host_that_keeps_refusing(tmp_path, site):
    links = [f"{i}.jpg" for i in range(20)]
    pages = {"https://dies.test/": _page(*links)}
    pages.update({f"https://dies.test/{link}": (403, {}, b"") for link in links})
    web, counts = _crawl(tmp_path, pages)
    assert len(web.asked(".jpg")) == REFUSALS and counts["skipped"] == 20


def test_leaves_a_host_that_stays_busy(tmp_path, site):
    web, counts = _crawl(tmp_path, {"https://dies.test/": _page("a.jpg", "b.jpg"),
                                    "https://dies.test/a.jpg": (429, {}, b""),
                                    "https://dies.test/b.jpg": _photo()})
    assert counts["images"] == 0
    assert len(web.asked("a.jpg")) == RETRIES + 1 and not web.asked("b.jpg")


def test_a_second_run_keeps_what_it_has(tmp_path, site):
    pages = {"https://dies.test/": _page("die.jpg"), "https://dies.test/die.jpg": _photo()}
    _crawl(tmp_path, pages)
    web, counts = _crawl(tmp_path, pages)
    assert counts["images"] == 0 and not web.asked("die.jpg")
    assert len(_rows(tmp_path, "manifest.csv")) == 1


def test_leaves_no_half_files(tmp_path, site):
    cut = 200, {"Content-Type": JPEG, "Content-Length": str(len(PHOTO) + 5)}, PHOTO
    _, counts = _crawl(tmp_path, {
        "https://dies.test/": _page("cut.jpg", "small.jpg", "page.jpg"), "https://dies.test/cut.jpg": cut,
        "https://dies.test/small.jpg": _photo(b"tiny"), "https://dies.test/page.jpg": _page("x")})
    assert counts["images"] == 0 and counts["skipped"] == 3
    assert not [path for path in (tmp_path / "test").rglob("*") if path.suffix in (".jpg", ".part")]


def test_a_dry_run_saves_nothing(tmp_path, site):
    web, counts = _crawl(tmp_path, {"https://dies.test/": _page("a.jpg", "b.jpg")}, dry_run=True, match="a")
    assert counts["images"] == 1 and not web.asked(".jpg")
    assert [row["url"] for row in _rows(tmp_path, "found.csv")] == ["https://dies.test/a.jpg"]


def test_limits_pages_and_images(tmp_path, site):
    pages = {"https://dies.test/": _page("a.jpg", "b.jpg", "a/", "b/"), "https://dies.test/a.jpg": _photo(),
             "https://dies.test/b.jpg": _photo(), "https://dies.test/a/": _page()}
    assert _crawl(tmp_path, pages, max_images=1)[1]["images"] == 1
    assert _crawl(tmp_path, pages, max_pages=2)[1]["pages"] == 2


@pytest.mark.parametrize("rules, path, allowed", [
    ("Disallow: /a", "/abc", False), ("Disallow: /a", "/b/a", True), ("Disallow:", "/x", True),
    ("Disallow: /a\nAllow: /a/b", "/a/b/c", True), ("Allow: /a\nDisallow: /a/b", "/a/b", False),
    ("Disallow: /a\nAllow: /a", "/a", True), ("Disallow: /*.jpg$", "/x/y.jpg", False),
    ("Disallow: /*.jpg$", "/x/y.jpg?s=1", True), ("Disallow: /*?", "/x?s=1", False),
    ("Disallow: /a*b*c", "/a-c-b", True), ("Disallow: /a%20b", "/a b", False),
    ("disallow : /a # not here", "/a", False), ("Disallow: /a$", "/ab", True)])
def test_robots_rules(rules, path, allowed):
    found, _ = parse_robots(f"User-agent: *\n{rules}\n")
    assert is_allowed(found, f"https://dies.test{path}") == allowed


def test_says_when_the_first_page_is_empty(tmp_path, site):
    said = []
    web = _Web({"https://dies.test/": _page()})
    fetcher = Fetcher(tmp_path, get=web.get, sleep=web.sleep, clock=lambda: web.now)
    Crawler("test", tmp_path, fetcher, say=said.append).run()
    assert "bot check" in said[0]


def test_robots_groups():
    text = ("\ufeffUser-agent: other\nDisallow: /\n\nUser-agent: Die-Photo-Crawler\nUser-agent: more\n"
            "Disallow: /ours\nCrawl-delay: 7\n\nUser-agent: *\nDisallow: /all\n")
    assert parse_robots(text) == ([(False, "/ours")], 7.0)
    assert parse_robots(text, "nobody") == ([(False, "/all")], 0.0)
    # seanriddle.com lists two names on one line.
    assert parse_robots("User-agent: * Googlebot\nDisallow: /x") == ([(False, "/x")], 0.0)


def test_hostile_robots_rules_stay_fast():
    rules, _ = parse_robots("User-agent: *\nDisallow: /" + "a*" * 2000 + "b$\n")
    assert is_allowed(rules, "https://dies.test/" + "a" * 5000)


def test_retry_after():
    assert retry_after("30", 0) == 30 and retry_after(None, 0) is None and retry_after("soon", 0) is None
    assert retry_after("Thu, 01 Jan 1970 00:02:00 GMT", 60) == 60


def test_page_links():
    page = ('<base href="/b/"><a href="x y.jpg#top">1</a><a href="x%20y.jpg">2</a><img src="//img.test/i.jpg">'
            '<a rel="nofollow" href="no/">3</a><a href="mailto:a@b">4</a><a href="http://[bad">5</a>')
    assert page_links(page, "https://dies.test/a/") == ["https://dies.test/b/x%20y.jpg", "https://img.test/i.jpg"]
    assert page_links('<meta name="robots" content="noindex, nofollow"><a href="a/">x</a>', "https://dies.test/") == []
    sitemap = '<?xml version="1.0"?><urlset><url><loc>https://dies.test/p?a=1&amp;b=2</loc></url></urlset>'
    assert page_links(sitemap, "https://dies.test/s.xml") == ["https://dies.test/p?a=1&b=2"]


def test_drops_tracking_parameters():
    page = '<a href="a.jpg?utm_source=x&amp;utm_content=y">1</a><a href="b.jpg?p=2&amp;utm_source=x">2</a>'
    assert page_links(page, "https://dies.test/") == ["https://dies.test/a.jpg", "https://dies.test/b.jpg?p=2"]


@pytest.mark.parametrize("url", [
    "https://dies.test/../../etc/x.jpg", "https://dies.test/%2e%2e/%2e%2e/x.jpg", "https://dies.test//x.jpg",
    "https://dies.test/a%2F..%2F..%2F..%2Fx.jpg", "https://dies.test/..\\..\\x.jpg", "https://dies.test/" + "n" * 900 + ".jpg"])
def test_file_names_stay_in_the_folder(tmp_path, url):
    path = file_path(url)
    assert not path.is_absolute() and ".." not in path.parts and path.suffix == ".jpg"
    assert (tmp_path / path).resolve().is_relative_to(tmp_path.resolve())
    assert max(map(len, path.parts)) <= crawl.NAME_LIMIT


@pytest.mark.parametrize("name", SITES)
def test_site_settings(name):
    crawler = Crawler(name, "unused", None)
    assert all(crawler._within(url) for url in crawler.start)
    assert not crawler._within("https://example.com/die.jpg")


@pytest.mark.parametrize("name, url, kind", [
    ("commons", "https://commons.wikimedia.org/wiki/File:Z80_die.JPG", "pages"),
    ("commons", "https://upload.wikimedia.org/wikipedia/commons/a/ab/Z80_die.jpg", "images"),
    ("commons", "https://upload.wikimedia.org/wikipedia/commons/thumb/a/ab/Z80.jpg/120px-Z80.jpg", None),
    ("commons", "https://commons.wikimedia.org/wiki/Category:Electronic_components", None),
    ("righto", "https://static.righto.com/images/8087-log/briggs.jpg", "images"),
    ("righto", "https://static.righto.com/images/8087-log/briggs-w600.jpg", None),
    ("caps0ff", "https://blogger.googleusercontent.com/img/b/R29/AVv/s1600/skip.png", "images"),
    ("caps0ff", "https://blogger.googleusercontent.com/img/b/R29/AVv/s320/skip.png", None),
    ("zeptobars", "https://zeptobars.com/en/?p=2", "pages"),
    ("zeptobars", "https://s.zeptobars.com/K586RU1-HD.jpg", "images"),
    ("seanriddle", "https://www.seanriddle.com/cop400.html", "pages"),
    ("seanriddle", "https://www.seanriddle.com/cfchip.jpg", "images"),
    ("happytrees", "https://happytrees.org/dieshots/Special:Categories", None)])
def test_site_patterns(name, url, kind):
    crawler = Crawler(name, "unused", None)
    assert bool(crawler.pages.fullmatch(url)) == (kind == "pages")
    assert bool(crawler.images.fullmatch(url)) == (kind == "images")


def test_leaves_out_photos_in_the_ledger(tmp_path, site):
    book = tmp_path / "ledger.csv"
    book.write_text(f"sha1,rom_sha1,result,rom,photo,note\n{hashlib.sha1(PHOTO).hexdigest()},,read,a.bin,,\n")
    pages = {"https://dies.test/": _page("old.jpg", "new.jpg"), "https://dies.test/old.jpg": _photo(),
             "https://dies.test/new.jpg": _photo(PHOTO[:-1] + b"!")}
    done = crawl.ledger_hashes(book)
    _crawl(tmp_path, pages, done=done)
    assert [row["url"] for row in _rows(tmp_path, "manifest.csv")] == ["https://dies.test/new.jpg"]
    assert [row["reason"] for row in _rows(tmp_path, "skipped.csv")] == [crawl.DONE]
    assert not list(tmp_path.glob("test/images/**/old.jpg*"))

    # A second run does not fetch it again; without the ledger it is wanted again.
    web, _ = _crawl(tmp_path, pages, done=done)
    assert not web.asked("old.jpg")
    web, _ = _crawl(tmp_path, pages)
    assert web.asked("old.jpg")


def test_refuses_a_ledger_without_hashes(tmp_path):
    (tmp_path / "x.csv").write_text("url\nhttps://dies.test/\n")
    with pytest.raises(ValueError):
        crawl.ledger_hashes(tmp_path / "x.csv")
