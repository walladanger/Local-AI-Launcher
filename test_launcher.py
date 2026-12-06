import json, unittest, os
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
import launcher as a

class LauncherTests(unittest.TestCase):
    def test_window_and_cache(self):
        root=tk.Tk();root.withdraw()
        try:
            app=a.App(root);root.update_idletasks()
            self.assertEqual(app.choice.get(),'Qwen Code')
            models=a.ollama_entries(Path(r'D:\MODELS\Ollama'))
            main,proj=models['qwen4:35b-a3b-q4_K_M']
            self.assertGreater(main.stat().st_size,30_000_000_000)
            self.assertGreater(proj.stat().st_size,500_000_000)
            self.assertTrue(app.model.is_file())
        finally:root.destroy()
    def test_cache_bad_paths_and_magic(self):
        with TemporaryDirectory() as temp:
            root=Path(temp); manifests=root/'manifests'/'registry.ollama.ai'/'library'/'demo';manifests.mkdir(parents=True)
            blob=root/'blobs';blob.mkdir();digest='sha256:'+'a'*64
            weight=blob/digest.replace(':','-');weight.write_bytes(b'GGUFgood')
            def manifest(s):
                (manifests/'test').write_text(json.dumps({'layers':[{'mediaType':'application/vnd.ollama.image.model','digest':s,'size':8}]}))
            manifest(digest);self.assertEqual(a.ollama_entries(root),{'demo:test':(weight,None)})
            weight.write_bytes(b'junkgood');self.assertEqual(a.ollama_entries(root),{})
            manifest('../outside');self.assertEqual(a.ollama_entries(root),{})
    def test_loopback_and_split(self):
        args=a.build_args('a','b','c',8787,8192,'unused',['one','two'])
        self.assertIn('127.0.0.1',args);self.assertNotIn('0.0.0.0',args)
        self.assertIn('1,1',args);self.assertIn('--mmproj',args);self.assertIn('--no-webui',args)
        self.assertNotIn('--tensor-split',a.build_args('a','b',None,8787,8192,'unused',[]))
    def test_provider_env(self):
        e=a.session_env('Qwen Code',8787,'test-token',8192)
        self.assertEqual(e['OPENAI_BASE_URL'],'http://127.0.0.1:8787/v1')
        self.assertEqual(e['OPENAI_MODEL'],'local-coder')
    def test_paths(self):
        self.assertTrue(a.valid_repo('author/tiny-GGUF')); self.assertFalse(a.valid_repo('../bad'))
        self.assertFalse(a.valid_repo('x/y/?query'));self.assertFalse(a.valid_repo('http://something/x'))

if __name__=='__main__':unittest.main(verbosity=2)