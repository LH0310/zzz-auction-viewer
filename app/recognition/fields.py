"""Numeric HUD readers. Separate the price glyph from the currency emblem."""
import re,unicodedata
import numpy as np
from game_rules import MAX_CARD_READING
from .clue_amount import split_number as split_number

def price_boxes(im,j):
    y=96*j
    # Find the right edge of the blue coin. Fixed left crops let it look like
    # a leading 9, especially at a centered three-digit auction price.
    b,g,r=np.moveaxis(im[176+y:193+y,628:658].astype('int16'),2,0)
    blue=(b>r+32)&(b>108)&(g>r+12)
    cols=np.flatnonzero(blue.sum(0)>=2)
    edge=int(cols[-1])+628 if cols.size>=3 else None
    start=edge+2 if edge is not None and 639<=edge<=655 else 648
    return (start,174+y,699,195+y),(max(642,start-2),176+y,697,193+y)

def price_pair(a,b,*,lot=False):
    def small(word):
        text,score=word
        if score<=.54:return None
        # Coin glyphs and OCR punctuation are not significant. Reject
        # anything with another digit, including an ambiguous thousands digit.
        raw=unicodedata.normalize('NFKC',text).strip()
        if re.search(r'[-+?]',raw):return None
        digits=re.sub(r'[^0-9]','',raw)
        if re.fullmatch(r'[1-9]00',digits) and re.search(r'(?<!\d)'+digits+r'\s*[。.,]?$',raw):
            return int(digits)
    left,right=small(a),small(b)
    if left and left==right:return left
    def parse(w):
        t,score=w
        if score<.67:return None
        t=unicodedata.normalize('NFKC',t).strip().replace(' ','').replace('.',',')
        m=re.fullmatch(r'([1-9]\d{2,5}|[1-9]\d{0,2},\d{3})[。]?',t)
        if not m:return None
        n=int(m[1].replace(',',''))
        if n%100 or n>(MAX_CARD_READING if lot else 100000):return None
        # A comma verifies that an apparent thousands digit belongs to the
        # price. Ungrouped four-digit readings require a grouped second crop.
        return n,',' in t or n<1000
    left,right=parse(a),parse(b)
    if left and right:
        if left[0]!=right[0] or not (left[1] or right[1]):return None
        return left[0]
    return None
