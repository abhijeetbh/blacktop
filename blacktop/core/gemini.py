import os
import logging
from decouple import config, UndefinedValueError
try:
    import google.generativeai as genai
except Exception:
    genai = None

logger = logging.getLogger(__name__)


def _configure_genai():
    """Configure genai with API key if available."""
    if not genai:
        return False
    
    # Try to get API key from .env or environment (check both key names)
    api_key = None
    try:
        api_key = config('GOOGLE_API_KEY', default=None)
    except UndefinedValueError:
        api_key = None
    
    if not api_key:
        try:
            api_key = config('GEMINI_API_KEY', default=None)
        except UndefinedValueError:
            api_key = None
    
    if not api_key:
        api_key = os.environ.get('GOOGLE_API_KEY')
    
    if not api_key:
        api_key = os.environ.get('GEMINI_API_KEY')
    
    if not api_key:
        return False
    
    # Strip quotes if present
    api_key = api_key.strip('"\'')
    
    try:
        if hasattr(genai, 'configure'):
            genai.configure(api_key=api_key)
            return True
    except Exception as e:
        logger.warning('Failed to configure google.generativeai client: %s', e)
        return False
    return False


def analyze_dataset(prompt: str, sample: str = ''):
    if not genai:
        return {'reply': 'google-generativeai not installed.'}
    
    # Check if API key is configured
    if not _configure_genai():
        return {
            'reply': 'Gemini API not configured. Set GOOGLE_API_KEY or GEMINI_API_KEY in .env file or as environment variable.'
        }
    
    full_prompt = f"Dataset sample:\n{sample}\n\nUser question:\n{prompt}"
    try:
        # google-generativeai 0.3.2+ uses GenerativeModel API
        if hasattr(genai, 'GenerativeModel'):
            # Try to find an available model
            model_name = None
            if hasattr(genai, 'list_models'):
                try:
                    models = genai.list_models()
                    for m in models:
                        if 'generateContent' in m.supported_generation_methods:
                            model_name = m.name.split('/')[-1]
                            break
                except Exception as e:
                    logger.warning('Failed to list models: %s', e)
            
            # Fallback to common model names if list_models fails
            if not model_name:
                for fallback_model in ['gemini-pro', 'gemini-1.5-flash', 'gemini-1.5-pro', 'gemini-1.0-pro']:
                    try:
                        model = genai.GenerativeModel(fallback_model)
                        response = model.generate_content(full_prompt)
                        if hasattr(response, 'text'):
                            return {'reply': response.text}
                        return {'reply': str(response)}
                    except Exception:
                        continue
                return {'reply': 'No compatible Gemini model found. Please check your API key and quota.'}
            
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(full_prompt)
            text = response.text if hasattr(response, 'text') else str(response)
            return {'reply': text}

        # fallback: try older direct generate_content if available
        if hasattr(genai, 'generate_content'):
            response = genai.generate_content(full_prompt)
            text = response.text if hasattr(response, 'text') else str(response)
            return {'reply': text}

        return {'reply': 'google-generativeai installed but no compatible API found.'}
    except Exception as e:
        logger.exception('Gemini request failed')
        return {'reply': f'Gemini request failed: {str(e)}'}
