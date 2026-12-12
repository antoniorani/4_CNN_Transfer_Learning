import json, hashlib, zipfile, shutil
from pathlib import Path
from collections import defaultdict, Counter

D = 2048
ROW_BYTES = D * 4

def prepare(source, target):
    source, target = Path(source), Path(target)
    target.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as z:
        def read(name):
            return z.read('assets/' + name)
        checksums = json.loads(read('checksums.json'))
        for name, expected in checksums.items():
            if hashlib.sha256(read(name)).hexdigest() != expected:
                raise ValueError(f'Checksum incorrecto: {name}')
        manifest = json.loads(read('manifest.json'))
        if (manifest['architecture'], manifest['feature_dim'], manifest['classes']) != ('InceptionV3', D, ['gato','perro']):
            raise ValueError('El ZIP no corresponde a Vision AI Lab.')
        catalog = {'manifest': manifest, 'packs': {}, 'splits': {}}
        for split, expected in [('train',6000),('validation',500),('test',500)]:
            records = json.loads(read(f'features/{split}.json'))
            features = read(f'features/{split}.f32')
            if len(records) != expected or len(features) != expected * ROW_BYTES or sorted(r['row'] for r in records) != list(range(expected)):
                raise ValueError(f'Filas incorrectas: {split}')
            if split == 'train':
                groups = defaultdict(list)
                for r in records: groups[r['source_id']].append(r)
                by_class = [[],[]]
                for group in groups.values():
                    group.sort(key=lambda r:r['variant'])
                    if [r['variant'] for r in group] != [0,1,2] or len({r['label'] for r in group}) != 1:
                        raise ValueError('Variantes incorrectas')
                    by_class[group[0]['label']].append(group)
                if [len(g) for g in by_class] != [1000,1000]: raise ValueError('Clases desequilibradas')
                pairs = [g for pair in zip(*by_class) for g in pair]
                chunks = [[r for group in pairs[i:i+200] for r in group] for i in range(0,2000,200)]
            else:
                if Counter(r['label'] for r in records) != {0:250,1:250}: raise ValueError('Clases desequilibradas')
                chunks = [records]
            catalog['splits'][split] = []
            for i, rows in enumerate(chunks):
                pack = f'{split}-{i:02d}'
                catalog['packs'][pack] = {'rows':len(rows),'feature_bytes':len(rows)*ROW_BYTES}
                with (target/f'{pack}.f32').open('wb') as f, zipfile.ZipFile(target/f'{pack}.zip','w',zipfile.ZIP_STORED) as images:
                    for offset, r in enumerate(rows):
                        pos = r['row']*ROW_BYTES
                        f.write(features[pos:pos+ROW_BYTES])
                        images.writestr(r['image'],read(r['image']))
                        record = {k:r[k] for k in ('row','id','source_id','label','image','variant','transform')}
                        record.update(pack=pack,offset=offset)
                        catalog['splits'][split].append(record)
                print(f'Preparado {pack}: {len(rows)} ejemplos')
        for name in z.namelist():
            if name.startswith(('assets/model/','assets/verification/')) and not name.endswith('/'):
                (target/Path(name).name).write_bytes(z.read(name))
        (target/'catalog.json').write_text(json.dumps(catalog,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
        (target/'origen.txt').write_text('Vision AI Lab — Autor: Antonio Ramos Nieto\nDataset: '+manifest['dataset_url']+'\nPesos: Keras InceptionV3 / ImageNet.\nRevisar derechos de redistribución antes de publicar las fotografías.\n',encoding='utf-8')
    model = json.loads((target/'model.json').read_text())
    for group in model['weightsManifest']:
        for path in group['paths']:
            if not (target/path).is_file(): raise ValueError(f'Falta {path}')
    files = [p for p in target.iterdir() if p.is_file()]
    if len(files) != 54 or max(p.stat().st_size for p in files) >= 25*1024**2: raise ValueError('Recursos incompletos o demasiado grandes')
    return files

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('zip'); p.add_argument('target',nargs='?',default='vision_assets')
    a=p.parse_args(); files=prepare(a.zip,a.target)
    print(f'{len(files)} archivos, {sum(f.stat().st_size for f in files)/1e6:.1f} MB')
