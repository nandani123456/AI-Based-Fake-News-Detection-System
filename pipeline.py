import re, requests
from urllib.parse import urlparse
from bs4 import BeautifulSoup
from newspaper import Article
from sumy.parsers.plaintext import PlaintextParser
from sumy.summarizers.text_rank import TextRankSummarizer
from sumy.nlp.tokenizers import Tokenizer
from transformers import pipeline as hf_pipeline
import numpy as np

TRUSTED_DOMAINS = {'bbc.com','reuters.com','ndtv.com','apnews.com','npr.org','nytimes.com','theguardian.com','cnn.com','washingtonpost.com','wsj.com'}
FAKE_DOMAINS = {'infowars.com','breitbart.com','naturalnews.com','beforeitsnews.com','yournewswire.com','theonion.com','clickhole.com'}

def extract_text_from_url(url: str) -> str:
    """Extract text content from URL with multiple fallback methods for various websites"""
    if not is_url(url):
        return ""
    
    print(f"Attempting to extract content from: {url}")
    
    # Method 1: Try newspaper library (best for news articles)
    try:
        print("Trying newspaper library...")
        art = Article(url)
        art.download()
        art.parse()
        if art.text and len(art.text.split()) > 5:  # Very lenient requirement
            print(f"Newspaper extraction successful: {len(art.text.split())} words")
            # Check if content is too short (likely homepage or list page)
            if len(art.text.split()) < 50:
                print("Warning: Content seems too short, might be a homepage or list page")
                # Don't return short content, let other methods try
                pass
            else:
                return art.text.strip()
        else:
            print("Newspaper extraction returned insufficient content")
    except Exception as e:
        print(f"Newspaper extraction failed: {e}")
    
    # Method 1.5: Try with different user agents
    try:
        print("Trying newspaper with custom user agent...")
        art = Article(url)
        art.config.browser_user_agent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        art.download()
        art.parse()
        if art.text and len(art.text.split()) > 5:
            print(f"Newspaper with custom UA successful: {len(art.text.split())} words")
            if len(art.text.split()) >= 50:
                return art.text.strip()
            else:
                print("Custom UA returned short content, continuing...")
        else:
            print("Newspaper with custom UA returned insufficient content")
    except Exception as e:
        print(f"Newspaper with custom UA failed: {e}")
    
    # Method 1.75: Try with different user agents and longer timeout
    try:
        print("Trying newspaper with extended timeout...")
        art = Article(url)
        art.config.browser_user_agent = 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        art.config.request_timeout = 30  # Increase timeout
        art.download()
        art.parse()
        if art.text and len(art.text.split()) > 5:
            print(f"Newspaper with extended timeout successful: {len(art.text.split())} words")
            if len(art.text.split()) >= 50:
                return art.text.strip()
            else:
                print("Extended timeout returned short content, continuing...")
        else:
            print("Newspaper with extended timeout returned insufficient content")
    except Exception as e:
        print(f"Newspaper with extended timeout failed: {e}")
    
    # Method 2: Enhanced requests + BeautifulSoup with multiple strategies
    try:
        print("Trying BeautifulSoup extraction...")
        # Use realistic browser headers
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'en-US,en;q=0.5',
            'Accept-Encoding': 'gzip, deflate',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
            'Cache-Control': 'no-cache',
            'Pragma': 'no-cache'
        }
        
        print(f"Making request to: {url}")
        response = requests.get(url, timeout=30, headers=headers, allow_redirects=True)
        response.raise_for_status()
        print(f"Request successful. Status: {response.status_code}, Content-Type: {response.headers.get('content-type', 'unknown')}")
        
        # Try different parsers
        parsers = ['lxml', 'html.parser', 'html5lib']
        soup = None
        for parser in parsers:
            try:
                print(f"Trying parser: {parser}")
                soup = BeautifulSoup(response.content, parser)
                print(f"Parser {parser} successful")
                break
            except Exception as e:
                print(f"Parser {parser} failed: {e}")
                continue
        
        if not soup:
            print("All parsers failed")
            return ""
        
        # Remove unwanted elements more comprehensively
        unwanted_selectors = [
            'script', 'style', 'nav', 'footer', 'header', 'aside', 'advertisement',
            '.ad', '.ads', '.advertisement', '.sidebar', '.menu', '.navigation',
            '.social-share', '.comments', '.related-articles', '.newsletter',
            '[class*="ad-"]', '[class*="banner"]', '[class*="promo"]',
            'noscript', 'iframe', 'embed', 'object'
        ]
        
        for selector in unwanted_selectors:
            for element in soup.select(selector):
                element.decompose()
        
        # Strategy 1: Look for semantic HTML5 article elements
        content_selectors = [
            'article',
            '[role="main"]',
            'main',
            '.article-content',
            '.post-content', 
            '.entry-content',
            '.content',
            '.story-body',
            '.article-body',
            '.post-body',
            '.entry-body',
            '.news-content',
            '.article-text',
            '.post-text',
            '.entry-text',
            '.story-text',
            '[data-module="ArticleBody"]',
            '.story-body__inner',
            '.article__body',
            '.post-content',
            '.entry-content',
            '.article-content',
            '.content-body',
            '.article-body-content',
            '.story-content',
            '.news-article-body',
            '.article-text-content',
            '[class*="article"]',
            '[class*="post"]',
            '[class*="entry"]',
            '[class*="story"]',
            '[class*="content"]',
            '[id*="article"]',
            '[id*="content"]',
            '[id*="story"]'
        ]
        
        text = ""
        for selector in content_selectors:
            elements = soup.select(selector)
            if elements:
                print(f"Found {len(elements)} elements with selector: {selector}")
                # Get text from all matching elements
                text = ' '.join([elem.get_text(strip=True) for elem in elements])
                word_count = len(text.split())
                print(f"Extracted {word_count} words with selector: {selector}")
                if word_count > 100:  # Good amount of content
                    print(f"Sufficient content found with selector: {selector}")
                    break
        
        # Strategy 2: If no semantic elements found, look for paragraphs
        if not text or len(text.split()) < 100:
            print("Trying paragraph extraction...")
            paragraphs = soup.find_all('p')
            if paragraphs:
                print(f"Found {len(paragraphs)} paragraphs")
                # Filter out very short paragraphs (likely navigation/menu items)
                meaningful_paragraphs = [p for p in paragraphs if len(p.get_text(strip=True).split()) > 10]
                if meaningful_paragraphs:
                    print(f"Found {len(meaningful_paragraphs)} meaningful paragraphs")
                    text = ' '.join([p.get_text(strip=True) for p in meaningful_paragraphs])
                    print(f"Paragraph extraction yielded {len(text.split())} words")
        
        # Strategy 3: Look for divs with substantial text content
        if not text or len(text.split()) < 100:
            print("Trying div extraction...")
            divs = soup.find_all('div')
            print(f"Found {len(divs)} divs")
            for div in divs:
                div_text = div.get_text(strip=True)
                if len(div_text.split()) > 200:  # Substantial content
                    # Check if it's likely article content (not navigation/menu)
                    if any(word in div_text.lower() for word in ['said', 'according', 'reported', 'announced', 'confirmed']):
                        print(f"Found substantial div content: {len(div_text.split())} words")
                        text = div_text
                        break
        
        # Strategy 4: If still no good content, try to extract from all paragraphs and combine
        if not text or len(text.split()) < 50:
            print("Trying comprehensive paragraph extraction...")
            all_paragraphs = soup.find_all(['p', 'div', 'span'])
            combined_text = ""
            
            for elem in all_paragraphs:
                elem_text = elem.get_text(strip=True)
                # Look for substantial paragraphs (likely article content)
                if len(elem_text.split()) > 15 and len(elem_text) > 100:
                    # Check for article-like content
                    if any(word in elem_text.lower() for word in ['said', 'according', 'reported', 'announced', 'confirmed', 'told', 'added', 'explained']):
                        combined_text += elem_text + " "
            
            if combined_text and len(combined_text.split()) > 50:
                print(f"Comprehensive extraction found {len(combined_text.split())} words")
                text = combined_text
        
        # Clean up the extracted text
        if text and len(text.split()) > 20:  # Reduced threshold
            print(f"Cleaning extracted text: {len(text.split())} words")
            # Remove extra whitespace and clean up
            lines = (line.strip() for line in text.splitlines())
            chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
            cleaned_text = ' '.join(chunk for chunk in chunks if chunk and len(chunk) > 3)
            
            # Remove common non-article content
            unwanted_phrases = [
                'cookie policy', 'privacy policy', 'terms of service', 'subscribe',
                'newsletter', 'follow us', 'share this', 'related articles',
                'advertisement', 'sponsored content', 'click here', 'read more',
                'sign up', 'log in', 'create account', 'forgot password'
            ]
            
            for phrase in unwanted_phrases:
                cleaned_text = cleaned_text.replace(phrase, '')
            
            final_text = cleaned_text.strip()
            print(f"Final cleaned text: {len(final_text.split())} words")
            return final_text
        else:
            print(f"Insufficient text extracted: {len(text.split()) if text else 0} words")
            
    except Exception as e:
        print(f"Enhanced extraction failed: {e}")
        import traceback
        traceback.print_exc()
    
    print("All extraction methods failed")
    return ""

def is_url(s: str) -> bool:
    return bool(re.match(r'^https?://', s.strip(), re.I))

def textrank_summarize(text: str, sentence_count=4) -> str:
    parser = PlaintextParser.from_string(text, Tokenizer('english'))
    summarizer = TextRankSummarizer()
    sentences = summarizer(parser.document, sentence_count)
    return ' '.join(str(s) for s in sentences)

def abstractive_summarize_hf(text: str, model_name='facebook/bart-large-cnn'):
    """Enhanced abstractive summarization with better error handling"""
    try:
        # Clean and validate input text
        if not text or len(text.strip()) < 50:
            return "Text too short for summarization."
        
        # Truncate text to avoid token limit issues
        max_chars = 4000  # Conservative limit for BART
        if len(text) > max_chars:
            text = text[:max_chars] + "..."
        
        # Initialize summarizer with error handling
        summarizer = hf_pipeline(
            'summarization', 
            model=model_name, 
            tokenizer=model_name,
            device=-1  # Use CPU to avoid GPU memory issues
        )
        
        # Generate summary with safe parameters
        out = summarizer(
            text, 
            max_length=min(130, len(text.split()) // 4),  # Adaptive max length
            min_length=min(60, len(text.split()) // 8),   # Adaptive min length
            do_sample=False, 
            truncation=True,
            num_beams=2,  # Reduce complexity
            early_stopping=True
        )
        
        return out[0]['summary_text']
        
    except Exception as e:
        print(f"BART summarization failed: {e}")
        # Fallback to TextRank
        return textrank_summarize(text, sentence_count=3)

def domain_trust_score(url_or_text: str) -> float:
    if is_url(url_or_text):
        host = urlparse(url_or_text).netloc.lower()
        parts = host.split('.')
        domain = '.'.join(parts[-2:]) if len(parts) >= 2 else host
        if domain in TRUSTED_DOMAINS:
            return 1.0
        elif domain in FAKE_DOMAINS:
            return 0.1  # Very low score for known fake news sites
        else:
            return 0.3  # Neutral score for unknown domains
    return 0.4  # Lower default score for text input

def combine_credibility(model_prob_real: float, domain_score: float) -> float:
    return float(0.8 * model_prob_real + 0.2 * domain_score)  # More weight on model prediction

class StudentPipeline:
    def __init__(self, text_clf, vectorizer, transformer_tokenizer=None, transformer_model=None, summarizer_model='textrank'):
        self.text_clf = text_clf
        self.vectorizer = vectorizer
        self.tok = transformer_tokenizer
        self.tmodel = transformer_model
        self.summarizer_model = summarizer_model

    def classify_proba(self, text: str) -> float:
        from models import predict_proba_safe
        X = self.vectorizer.transform([text])
        p = predict_proba_safe(self.text_clf, X)[0]
        return float(p)

    def transformer_proba(self, raw_text: str) -> float:
        from transformer_train import transformer_predict_proba
        return float(transformer_predict_proba(self.tok, self.tmodel, [raw_text])[0])

    def summarize(self, text: str) -> str:
        """Enhanced summarization with better error handling"""
        try:
            if self.summarizer_model == 'textrank':
                return textrank_summarize(text, sentence_count=4)
            elif self.summarizer_model == 'bart':
                return abstractive_summarize_hf(text, model_name='facebook/bart-large-cnn')
            elif self.summarizer_model == 't5':
                return abstractive_summarize_hf(text, model_name='t5-small')
            else:
                return textrank_summarize(text, sentence_count=4)
        except Exception as e:
            print(f"Summarization failed, using fallback: {e}")
            # Always fallback to TextRank if other methods fail
            return textrank_summarize(text, sentence_count=3)

    def run(self, input_text_or_url: str):
        raw = extract_text_from_url(input_text_or_url) if is_url(input_text_or_url) else input_text_or_url
        
        # Very lenient content requirement - reduce from 10 to 3 words
        if not raw or len(raw.split()) < 3:
            # For very short content, provide a basic analysis
            if is_url(input_text_or_url):
                return {
                    'label': 'Real',  # Default to Real for URLs
                    'probability': 0.6,
                    'credibility_score': 0.5,
                    'summary': 'URL content could not be extracted. Please try copying and pasting the article text directly.',
                    'trusted_tip': 'Try copying and pasting the article text directly for better analysis.'
                }
            else:
                return {
                    'label': 'Real',  # Default to Real for short text
                    'probability': 0.6,
                    'credibility_score': 0.5,
                    'summary': 'Text is too short for detailed analysis.',
                    'trusted_tip': 'Please provide a longer article for more accurate analysis.'
                }
        
        from preprocessing import clean_text
        clean = clean_text(raw)
        
        if self.tok and self.tmodel:
            prob_real = self.transformer_proba(raw)
        else:
            prob_real = self.classify_proba(clean)
        
        # Debug: Print probability for debugging
        print(f"Debug - Raw probability: {prob_real}")
        
        # Ensure we always get a valid classification
        if prob_real < 0.4:
            label = 'Fake'
            confidence = 0.7
        elif prob_real > 0.6:
            label = 'Real'
            confidence = 0.8
        else:
            # For middle range, analyze content for keywords
            text_lower = raw.lower()
            fake_keywords = ['breaking', 'shocking', 'exclusive', 'conspiracy', 'cover-up', 'secret', 'hidden', 'leaked']
            real_keywords = ['according to', 'study shows', 'research', 'official', 'confirmed', 'reported']
            
            fake_count = sum(1 for word in fake_keywords if word in text_lower)
            real_count = sum(1 for word in real_keywords if word in text_lower)
            
            if fake_count > real_count:
                label = 'Fake'
                confidence = 0.6
            else:
                label = 'Real'
                confidence = 0.6
        summary = self.summarize(raw)
        dscore = domain_trust_score(input_text_or_url)
        credibility = combine_credibility(prob_real, dscore)
        
        # Better tip based on actual analysis
        if label == 'Fake':
            tip = '⚠️ This article appears unreliable. Consider cross-checking with BBC, Reuters, or NDTV.'
        elif credibility > 0.7:
            tip = '✅ This article appears to be from a reliable source, but always verify with multiple sources.'
        else:
            tip = '⚠️ Mixed signals detected. Verify this information with multiple reputable sources.'
            
        return {
            'label': label,
            'probability': round(float(confidence), 3),  # Use the calculated confidence
            'credibility_score': round(float(credibility), 3),
            'summary': summary,
            'trusted_tip': tip
        }


