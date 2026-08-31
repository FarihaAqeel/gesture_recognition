import urllib.request
import bz2
import shutil

url = 'https://raw.githubusercontent.com/davisking/dlib-models/master/shape_predictor_68_face_landmarks.dat.bz2'
compressed_path = 'shape_predictor_68_face_landmarks.dat.bz2'

print('Downloading...')
urllib.request.urlretrieve(url, compressed_path)
print('Downloaded!')

print('Extracting...')
with bz2.BZ2File(compressed_path, 'rb') as f_in:
    with open('shape_predictor_68_face_landmarks.dat', 'wb') as f_out:
        shutil.copyfileobj(f_in, f_out)
print('Done!')