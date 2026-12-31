from pathlib import Path
import json
import shutil
import sys

root = Path(__file__).resolve().parent
feed = root / 'published.json'
if '--refresh' in sys.argv:
    import updates
    updates.CACHE = feed
    result = updates.refresh()
    print(result['updated'], len(result['recent']), 'recent earthquakes')

if '--build' in sys.argv:
    dest = root / 'public'
    dest.mkdir(exist_ok=True)
    data = json.loads(feed.read_text())
    assert data['weeks'] and data['updated']
    data['status'] = 'Scheduled'
    (dest / 'current.json').write_text(json.dumps(data, allow_nan=False))
    html = (root / 'dashboard.html').read_text(encoding='utf8')
    assert "fetch('/api/current'" in html
    html = html.replace("fetch('/api/current'", "fetch('/current.json'")
    html = html.replace('Observations update hourly.', 'Observation checks scheduled every two hours.')
    html = html.replace('setInterval(syncFeed,60000)', 'setInterval(syncFeed,900000)')
    (dest / 'index.html').write_text(html, encoding='utf8')
