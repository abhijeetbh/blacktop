import os
import io
import json
from datetime import datetime
from pathlib import Path

from django.conf import settings
from django.http import JsonResponse, HttpResponse, HttpResponseBadRequest
from django.shortcuts import render, redirect

import pandas as pd
import numpy as np

from . import gemini as gemini_api

from blacktop import firebase_init


BASE_DIR = Path(settings.BASE_DIR)
UPLOAD_DIR = BASE_DIR / 'media' / 'uploads'
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


def index(request):
	return redirect('core:visualize')


def visualize(request):
	return render(request, 'core/visualize.html')


def upload_file(request):
	if request.method == 'POST' and request.FILES.get('file'):
		f = request.FILES['file']
		filename = f.name
		save_path = UPLOAD_DIR / filename
		with open(save_path, 'wb') as out:
			for chunk in f.chunks():
				out.write(chunk)

		# try parse columns
		try:
			df = pd.read_csv(save_path)
		except Exception:
			try:
				df = pd.read_excel(save_path)
			except Exception:
				df = None

		columns = list(df.columns) if df is not None else []

		# Upload to Firebase Storage (optional) and store metadata in Firestore if available
		storage_url = None
		sample_csv = None
		if df is not None:
			try:
				sample_csv = df.head(10).to_csv(index=False)
			except Exception:
				sample_csv = None
	
		if firebase_init.storage_bucket:
			try:
				blob = firebase_init.storage_bucket.blob(f'uploads/{filename}')
				blob.upload_from_filename(str(save_path))
				# prefer public_url when available, otherwise provide gs:// path
				storage_url = getattr(blob, 'public_url', None) or f'gs://{firebase_init.storage_bucket.name}/{blob.name}'
			except Exception:
				storage_url = None

		if firebase_init.firestore_client:
			doc = {
				'name': filename,
				'filename': filename,
				'columns': columns,
				'uploaded_at': datetime.utcnow(),
				'storage_url': storage_url,
				'sample': sample_csv,
			}
			try:
				# use filename as id document could be many; add auto id
				firebase_init.firestore_client.collection('tables').add(doc)
			except Exception:
				pass

		return redirect('core:visualize')
	return HttpResponseBadRequest('Only POST file uploads supported')


def api_list_tables(request):
	results = []
	if firebase_init.firestore_client:
		try:
			docs = firebase_init.firestore_client.collection('tables').stream()
			for d in docs:
				data = d.to_dict()
				results.append({
					'id': d.id,
					'name': data.get('name'),
					'filename': data.get('filename'),
					'columns': data.get('columns', []),
					'storage_url': data.get('storage_url')
				})
		except Exception:
			results = []
	else:
		# fallback: list files in media/uploads
		for p in UPLOAD_DIR.iterdir():
			if p.is_file():
				results.append({'id': str(p.name), 'name': p.name, 'filename': p.name, 'columns': []})
	return JsonResponse({'tables': results})


def api_table_columns(request):
	filename = request.GET.get('filename')
	if not filename:
		return JsonResponse({'columns': []})
	path = UPLOAD_DIR / filename
	if not path.exists():
		return JsonResponse({'columns': []})
	try:
		df = pd.read_csv(path)
	except Exception:
		try:
			df = pd.read_excel(path)
		except Exception:
			return JsonResponse({'columns': []})
	return JsonResponse({'columns': list(df.columns)})


def api_chart_data(request):
	filename = request.GET.get('filename')
	cols = request.GET.getlist('cols[]') or request.GET.get('cols')
	if isinstance(cols, str):
		try:
			cols = json.loads(cols)
		except Exception:
			cols = [cols]
	if not filename or not cols:
		return JsonResponse({'error': 'missing parameters'}, status=400)
	path = UPLOAD_DIR / filename
	if not path.exists():
		return JsonResponse({'error': 'file not found'}, status=404)
	try:
		df = pd.read_csv(path)
	except Exception:
		df = pd.read_excel(path)
	data = {c: df[c].tolist() for c in cols if c in df.columns}
	return JsonResponse({'data': data})


def _apply_lowpass(series, cutoff=0.1):
	# simple exponential moving average as demo
	return series.ewm(alpha=cutoff).mean()


def _apply_highpass(series, cutoff=0.1):
	return series - series.ewm(alpha=cutoff).mean()


def _apply_fft(series):
	vals = np.asarray(series.fillna(0).astype(float))
	fft = np.fft.rfft(vals)
	freqs = np.fft.rfftfreq(len(vals))
	return freqs, np.abs(fft)


def process_pipeline(request):
	if request.method == 'GET':
		return render(request, 'core/process.html')
	# POST: expect JSON payload with filename and operations
	try:
		payload = json.loads(request.body)
	except Exception:
		payload = request.POST
	filename = payload.get('filename')
	operations = payload.get('operations', [])
	if not filename:
		return JsonResponse({'error': 'filename required'}, status=400)
	path = UPLOAD_DIR / filename
	if not path.exists():
		return JsonResponse({'error': 'file missing'}, status=404)
	try:
		df = pd.read_csv(path)
	except Exception:
		df = pd.read_excel(path)

	# Apply operations sequentially
	for op in operations:
		kind = op.get('type')
		column = op.get('column')
		if kind == 'lowpass' and column in df.columns:
			df[column] = _apply_lowpass(df[column], cutoff=op.get('cutoff', 0.1))
		elif kind == 'highpass' and column in df.columns:
			df[column] = _apply_highpass(df[column], cutoff=op.get('cutoff', 0.1))
		elif kind == 'fft' and column in df.columns:
			# store FFT result as new columns
			freqs, mags = _apply_fft(df[column])
			# keep first N frequencies
			n = min(len(freqs), 50)
			df[f'{column}_fft_mag'] = list(mags) + [0] * (len(df) - len(mags))
		elif kind == 'kalman' and column in df.columns:
			# simple kalman-like smoothing (EMA with small alpha)
			df[column] = df[column].ewm(alpha=0.05).mean()

	# return cleaned CSV as attachment
	buf = io.StringIO()
	df.to_csv(buf, index=False)
	buf.seek(0)
	resp = HttpResponse(buf.getvalue(), content_type='text/csv')
	resp['Content-Disposition'] = f'attachment; filename="{filename.rsplit(".",1)[0]}_cleaned.csv"'
	return resp


def analyze_page(request):
	if request.method == 'GET':
		return render(request, 'core/analyze.html')
	# POST: ask gemini about a dataset or uploaded file
	payload = json.loads(request.body)
	filename = payload.get('filename')
	prompt = payload.get('prompt', '')
	# load a sample of data
	sample_text = ''
	if filename:
		path = UPLOAD_DIR / filename
		if path.exists():
			try:
				df = pd.read_csv(path)
			except Exception:
				df = pd.read_excel(path)
			sample_text = df.head(10).to_csv(index=False)

	try:
		answer = gemini_api.analyze_dataset(prompt=prompt, sample=sample_text)
	except Exception:
		answer = {'reply': 'Gemini integration not configured. Please set API credentials.'}
	return JsonResponse(answer)


def format_page(request):
	if request.method == 'GET':
		return render(request, 'core/format.html')
	data = json.loads(request.body)
	filename = data.get('filename')
	main_column = data.get('main_column')
	class_size = int(data.get('class_size', 500))
	calculations = data.get('calculations', [])
	path = UPLOAD_DIR / filename
	if not path.exists():
		return JsonResponse({'error': 'file missing'}, status=404)
	try:
		df = pd.read_csv(path)
	except Exception:
		df = pd.read_excel(path)

	if main_column not in df.columns:
		return JsonResponse({'error': 'main column missing'}, status=400)

	minv = int(np.floor(df[main_column].min() / class_size) * class_size)
	maxv = int(np.ceil(df[main_column].max() / class_size) * class_size)
	ranges = []
	rows = []
	for start in range(minv, maxv, class_size):
		end = start + class_size
		mask = (df[main_column] >= start) & (df[main_column] < end)
		subset = df[mask]
		row = {'range': f'{start}-{end}'}
		for calc in calculations:
			col = calc.get('column')
			func = calc.get('func')
			if col not in df.columns:
				row[f'{col}_{func}'] = None
				continue
			if func == 'max':
				row[f'{col}_{func}'] = float(subset[col].max()) if not subset.empty else None
			elif func == 'sum':
				row[f'{col}_{func}'] = float(subset[col].sum()) if not subset.empty else None
			elif func == 'mean':
				row[f'{col}_{func}'] = float(subset[col].mean()) if not subset.empty else None
			elif func == 'count':
				row[f'{col}_{func}'] = int(subset.shape[0])
		rows.append(row)

	out_df = pd.DataFrame(rows)
	buf = io.BytesIO()
	with pd.ExcelWriter(buf, engine='openpyxl') as writer:
		out_df.to_excel(writer, index=False, sheet_name='formatted')
	buf.seek(0)
	resp = HttpResponse(buf.read(), content_type='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
	resp['Content-Disposition'] = f'attachment; filename="{filename.rsplit(".",1)[0]}_formatted.xlsx"'
	return resp

