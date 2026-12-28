from pathlib import Path
f=Path.home()/'Desktop'/'羊只行为识别异常检查.url'
p=Path('private/index.html').resolve(strict=True)
s='[InternetShortcut]\nURL='+p.as_uri()+'\n'
if not f.exists():
 with f.open('x',encoding='ascii') as h:h.write(s)
assert f.read_text(encoding='ascii')==s
print(f)
