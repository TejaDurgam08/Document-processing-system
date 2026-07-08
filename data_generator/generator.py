import os
import random
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import math

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

# Seed for reproducibility
random.seed(42)
np.random.seed(42)

# Lists of fake data
FIRST_NAMES = ["Amit", "Rohan", "Priya", "Sunita", "Deepak", "Aarav", "Neha", "Vikram", "Anjali", "Suresh", "Rahul", "Aditi", "John", "Sarah", "David", "Emma"]
LAST_NAMES = ["Sharma", "Verma", "Patel", "Singh", "Gupta", "Kumar", "Joshi", "Mehra", "Nair", "Reddy", "Smith", "Johnson", "Brown", "Davis"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Chennai", "Hyderabad", "Pune", "Kolkata", "Ahmedabad"]
STREETS = ["MG Road", "Brigade Road", "Link Road", "Park Street", "Vikas Marg", "Bannerghatta Road", "Koramangala 8th Block"]
BANK_NAMES = ["HDFC Bank", "ICICI Bank", "State Bank of India", "Axis Bank", "Canara Bank"]
UTILITY_PROVIDERS = ["BESCOM Electricity", "Delhi Jal Board", "Tata Power", "Adani Gas", "Airtel Broadband"]
DESCRIPTIONS = ["Web Development Services", "Cloud Hosting Fee", "Office Supplies", "Consulting Charges", "Marketing Campaign", "Server Maintenance"]

def generate_random_pan():
    # Format: 5 letters, 4 digits, 1 letter
    chars = "".join(random.choices("ABCDEFGHIJKLMNOPQRSTUVWXYZ", k=5))
    digits = "".join(random.choices("0123456789", k=4))
    last_char = random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return f"{chars}{digits}{last_char}"

def generate_random_aadhaar():
    # Format: 4 digits, 4 digits, 4 digits
    p1 = "".join(random.choices("23456789", k=1) + random.choices("0123456789", k=3))
    p2 = "".join(random.choices("0123456789", k=4))
    p3 = "".join(random.choices("0123456789", k=4))
    return f"{p1} {p2} {p3}"

def generate_random_passport():
    # Format: 1 letter, 7 digits
    letter = random.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ")
    digits = "".join(random.choices("0123456789", k=7))
    return f"{letter}{digits}"

def generate_random_dl():
    # Format: e.g., KA51 20201234567 or DL14 20180098765
    state = random.choice(["KA", "DL", "MH", "TN", "AP", "TS"])
    code = "".join(random.choices("0123456789", k=2))
    year = str(random.randint(2010, 2025))
    num = "".join(random.choices("0123456789", k=7))
    return f"{state}{code} {year}{num}"

def generate_random_dob():
    day = random.randint(1, 28)
    month = random.randint(1, 12)
    year = random.randint(1970, 2005)
    return f"{day:02d}/{month:02d}/{year}"

def generate_random_date():
    day = random.randint(1, 28)
    month = random.randint(1, 12)
    year = random.randint(2023, 2026)
    return f"{day:02d}/{month:02d}/{year}"

def generate_random_ifsc(bank_name):
    code = "0000000"
    prefix = "SBIN"
    if "HDFC" in bank_name:
        prefix = "HDFC"
    elif "ICICI" in bank_name:
        prefix = "ICIC"
    elif "Axis" in bank_name:
        prefix = "UTIB"
    elif "Canara" in bank_name:
        prefix = "CNRB"
    digits = "".join(random.choices("0123456789", k=6))
    return f"{prefix}0{digits}"

def get_font(size):
    # Try to load Windows system font, fallback to default if not available
    font_paths = [
        "C:\\Windows\\Fonts\\arial.ttf",
        "C:\\Windows\\Fonts\\calibri.ttf",
        "C:\\Windows\\Fonts\\Segoe UI.ttf"
    ]
    for path in font_paths:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()

def apply_image_distortions(img, max_rotation=10):
    # Convert image to numpy for cv2-like operations or use PIL
    # Rotate
    angle = random.uniform(-max_rotation, max_rotation)
    # Generate background color (slight off-white / gray)
    bg_color = (random.randint(235, 250), random.randint(235, 250), random.randint(235, 250))
    rotated = img.rotate(angle, expand=True, fillcolor=bg_color, resample=Image.Resampling.BICUBIC)
    
    # Resize to config size for classifier, but keep high-res for OCR training
    # For classification, we resize. For data folder structure, we save a high-res image, and the classification code will resize it.
    
    # Add minor noise / shading
    draw = ImageDraw.Draw(rotated)
    w, h = rotated.size
    # Draw simple gradient shadow
    overlay = Image.new("RGBA", rotated.size, (0, 0, 0, 0))
    overlay_draw = ImageDraw.Draw(overlay)
    shadow_opacity = random.randint(10, 30)
    # A soft light source from top-left or top-right
    if random.random() > 0.5:
        overlay_draw.polygon([(0, 0), (w, 0), (0, h)], fill=(0, 0, 0, shadow_opacity))
    else:
        overlay_draw.polygon([(0, 0), (w, 0), (w, h)], fill=(255, 255, 255, shadow_opacity))
    
    final_img = Image.alpha_composite(rotated.convert("RGBA"), overlay).convert("RGB")
    return final_img, angle

class SyntheticGenerator:
    def __init__(self):
        # We will save NER annotations in the spaCy v3 format: (text, {"entities": [(start, end, label), ...]})
        self.ner_dataset = []

    def save_ner_annotation(self, full_text, entities):
        # Clean entities: filter overlapping entities and invalid ranges
        valid_entities = []
        for start, end, label in entities:
            # Check overlap
            overlap = False
            for s, e, l in valid_entities:
                if not (end <= s or start >= e):
                    overlap = True
                    break
            if not overlap and start < end and start >= 0 and end <= len(full_text):
                valid_entities.append((start, end, label))
        
        self.ner_dataset.append({
            "text": full_text,
            "entities": valid_entities
        })

    def generate_aadhaar_card(self):
        # Data
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        dob = generate_random_dob()
        gender = random.choice(["Male", "Female"])
        aadhaar = generate_random_aadhaar()
        address = f"{random.randint(10, 999)}, {random.choice(STREETS)}, {random.choice(CITIES)}, Pin - {random.randint(110001, 700001)}"
        
        # Build image
        img = Image.new("RGB", (600, 380), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # Border and background details (Aadhaar style)
        draw.rectangle([(10, 10), (590, 370)], outline=(180, 200, 180), width=4)
        draw.rectangle([(15, 15), (585, 365)], outline=(220, 100, 50), width=2) # saffron outer
        
        # Header
        draw.text((150, 25), "GOVERNMENT OF INDIA", font=get_font(20), fill=(180, 50, 50))
        draw.text((180, 50), "UNIQUE IDENTIFICATION AUTHORITY OF INDIA", font=get_font(12), fill=(30, 30, 30))
        
        # Draw fake photo box
        draw.rectangle([(40, 100), (160, 240)], fill=(200, 200, 220), outline=(100, 100, 100), width=1)
        draw.text((80, 160), "PHOTO", font=get_font(12), fill=(100, 100, 100))
        
        # Text fields
        draw.text((200, 100), "To,", font=get_font(12), fill=(50, 50, 50))
        draw.text((200, 120), f"Name: {name}", font=get_font(16), fill=(0, 0, 0))
        draw.text((200, 145), f"DOB: {dob}", font=get_font(14), fill=(0, 0, 0))
        draw.text((200, 170), f"Gender: {gender}", font=get_font(14), fill=(0, 0, 0))
        
        # Address split into two lines for drawing
        draw.text((200, 195), "Address:", font=get_font(12), fill=(50, 50, 50))
        addr_parts = address.split(", Pin - ")
        draw.text((200, 215), addr_parts[0][:35], font=get_font(12), fill=(30, 30, 30))
        draw.text((200, 235), f"Pin - {addr_parts[1]}", font=get_font(12), fill=(30, 30, 30))
        
        # Aadhaar number at the bottom center
        draw.text((180, 290), f"Aadhaar No: {aadhaar}", font=get_font(24), fill=(180, 50, 50))
        
        # Save structured text and entities
        full_text = f"GOVERNMENT OF INDIA\nName: {name}\nDOB: {dob}\nGender: {gender}\nAddress: {address}\nAadhaar No: {aadhaar}"
        
        # Extract character offsets
        entities = []
        # Name
        n_start = full_text.find(name)
        entities.append((n_start, n_start + len(name), "NAME"))
        # DOB
        dob_start = full_text.find(dob)
        entities.append((dob_start, dob_start + len(dob), "DOB"))
        # Gender
        gen_start = full_text.find(gender)
        entities.append((gen_start, gen_start + len(gender), "GENDER"))
        # Address
        addr_start = full_text.find(address)
        entities.append((addr_start, addr_start + len(address), "ADDRESS"))
        # Aadhaar
        a_start = full_text.find(aadhaar)
        entities.append((a_start, a_start + len(aadhaar), "AADHAAR_NUMBER"))
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_pan_card(self):
        # Data
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        father_name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        dob = generate_random_dob()
        pan = generate_random_pan()
        
        # Build image
        img = Image.new("RGB", (600, 380), color=(10, 80, 100)) # Dark cyan/teal background
        draw = ImageDraw.Draw(img)
        
        # Border
        draw.rectangle([(10, 10), (590, 370)], outline=(255, 215, 0), width=3) # Gold border
        
        # Header
        draw.text((50, 25), "INCOME TAX DEPARTMENT", font=get_font(20), fill=(255, 255, 255))
        draw.text((50, 55), "GOVT. OF INDIA", font=get_font(12), fill=(255, 255, 255))
        
        # Photo box
        draw.rectangle([(40, 100), (140, 220)], fill=(200, 200, 220), outline=(255, 255, 255))
        draw.text((70, 150), "PHOTO", font=get_font(10), fill=(50, 50, 50))
        
        # Sign box
        draw.rectangle([(40, 240), (140, 280)], fill=(255, 255, 255))
        draw.text((50, 250), "Signature", font=get_font(12), fill=(0, 0, 100))
        
        # Fields
        draw.text((180, 100), "Name / नाम", font=get_font(10), fill=(200, 200, 200))
        draw.text((180, 115), name.upper(), font=get_font(16), fill=(255, 255, 255))
        
        draw.text((180, 145), "Father's Name / पिता का नाम", font=get_font(10), fill=(200, 200, 200))
        draw.text((180, 160), father_name.upper(), font=get_font(14), fill=(255, 255, 255))
        
        draw.text((180, 195), "Date of Birth / जन्म तिथि", font=get_font(10), fill=(200, 200, 200))
        draw.text((180, 210), dob, font=get_font(14), fill=(255, 255, 255))
        
        draw.text((180, 245), "Permanent Account Number / स्थायी खाता संख्या", font=get_font(10), fill=(200, 200, 200))
        draw.text((180, 260), pan, font=get_font(22), fill=(255, 255, 0)) # Yellow PAN
        
        # Text and annotations
        full_text = f"INCOME TAX DEPARTMENT GOVT. OF INDIA\nName: {name}\nFather's Name: {father_name}\nDOB: {dob}\nPAN Number: {pan}"
        
        entities = []
        n_start = full_text.find(name)
        entities.append((n_start, n_start + len(name), "NAME"))
        dob_start = full_text.find(dob)
        entities.append((dob_start, dob_start + len(dob), "DOB"))
        pan_start = full_text.find(pan)
        entities.append((pan_start, pan_start + len(pan), "PAN_NUMBER"))
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_driving_license(self):
        # Data
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        dob = generate_random_dob()
        dl_num = generate_random_dl()
        address = f"{random.randint(10, 999)}, {random.choice(STREETS)}, {random.choice(CITIES)}, Pin - {random.randint(110001, 700001)}"
        
        # Build image
        img = Image.new("RGB", (600, 380), color=(240, 248, 255)) # Alice blue
        draw = ImageDraw.Draw(img)
        
        # Border
        draw.rectangle([(10, 10), (590, 370)], outline=(70, 130, 180), width=4)
        
        # Header
        draw.text((150, 20), "UNION OF INDIA DRIVING LICENSE", font=get_font(18), fill=(25, 25, 112))
        draw.text((150, 45), "TRANSPORT DEPARTMENT", font=get_font(12), fill=(70, 70, 70))
        
        # DL Number
        draw.text((30, 75), f"LIC NO: {dl_num}", font=get_font(16), fill=(139, 0, 0))
        
        # Photo
        draw.rectangle([(30, 110), (140, 240)], fill=(200, 200, 210), outline=(100, 100, 100))
        draw.text((65, 170), "PHOTO", font=get_font(12), fill=(50, 50, 50))
        
        # Fields
        draw.text((170, 110), "Name:", font=get_font(12), fill=(50, 50, 50))
        draw.text((170, 128), name, font=get_font(16), fill=(0, 0, 0))
        
        draw.text((170, 155), "DOB:", font=get_font(12), fill=(50, 50, 50))
        draw.text((220, 155), dob, font=get_font(14), fill=(0, 0, 0))
        
        draw.text((170, 180), "Address:", font=get_font(12), fill=(50, 50, 50))
        addr_lines = [address[:32], address[32:]]
        draw.text((170, 200), addr_lines[0], font=get_font(12), fill=(30, 30, 30))
        if addr_lines[1]:
            draw.text((170, 218), addr_lines[1].strip(), font=get_font(12), fill=(30, 30, 30))
            
        draw.text((30, 290), "VALIDITY: NON-TRANSPORT TILL 15/09/2040", font=get_font(12), fill=(0, 100, 80))
        
        # Text and annotations
        full_text = f"UNION OF INDIA DRIVING LICENSE\nLic No: {dl_num}\nName: {name}\nDOB: {dob}\nAddress: {address}"
        
        entities = []
        n_start = full_text.find(name)
        entities.append((n_start, n_start + len(name), "NAME"))
        dob_start = full_text.find(dob)
        entities.append((dob_start, dob_start + len(dob), "DOB"))
        addr_start = full_text.find(address)
        entities.append((addr_start, addr_start + len(address), "ADDRESS"))
        # Let's treat Lic No as passport / identity. DL number is a generic identity number, let's tag it as passport number or add it to configuration.
        # Actually, DL is not strictly listed under specific NER labels in config except standard fields, but let's label it or skip it.
        # Wait, config.py has: "PAN_NUMBER", "AADHAAR_NUMBER", "PASSPORT_NUMBER".
        # Let's map DL Lic No to AADHAAR_NUMBER or PASSPORT_NUMBER, or let's just make sure we capture it if needed. Let's map DL Lic No as AADHAAR_NUMBER or PASSPORT_NUMBER? Better to treat DL number as PASSPORT_NUMBER or AADHAAR_NUMBER, or add DL_NUMBER to NER_LABELS in config.
        # Wait! Let's update config.py to support DL_NUMBER, or just map DL Lic No as "PASSPORT_NUMBER" or "AADHAAR_NUMBER" or just not annotate it as entity but let's classify correctly.
        # Let's add DL_NUMBER to `config.py`. Oh, let's keep DL_NUMBER as identity number. To avoid errors, let's update DL annotations if we want. Wait, DL is not one of the fields specifically listed in config.py under "Identity" fields.
        # In config.py: "PAN Number, Aadhaar Number, Passport Number". We don't have DL Number in the entity list (see config.py config line 29: PAN_NUMBER, AADHAAR_NUMBER, PASSPORT_NUMBER).
        # Let's just not extract DL number, or we can extract DL number as PASSPORT_NUMBER or add DL_NUMBER.
        # Let's just add DL_NUMBER to config.py if we want, or keep it simple. Let's check config.py: it had `PAN_NUMBER`, `AADHAAR_NUMBER`, `PASSPORT_NUMBER`.
        # That's perfectly fine, we don't have to extract DL number. We just extract Name, DOB, and Address for Driving License!
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_passport(self):
        # Data
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}".upper()
        dob = generate_random_dob()
        passport_num = generate_random_passport()
        gender = random.choice(["M", "F"])
        expiry = f"15/09/2034"
        
        # Build image
        img = Image.new("RGB", (600, 380), color=(250, 245, 230)) # Off-white yellowish paper page
        draw = ImageDraw.Draw(img)
        
        # Border
        draw.rectangle([(10, 10), (590, 370)], outline=(120, 100, 80), width=3)
        
        # Header
        draw.text((200, 20), "REPUBLIC OF INDIA", font=get_font(18), fill=(0, 0, 50))
        draw.text((200, 45), "PASSPORT / पासपोर्ट", font=get_font(14), fill=(0, 0, 50))
        
        # Photo box
        draw.rectangle([(30, 90), (150, 230)], fill=(200, 200, 200), outline=(50, 50, 50))
        draw.text((70, 150), "PHOTO", font=get_font(12), fill=(50, 50, 50))
        
        # Passport Details
        draw.text((180, 80), "Type / प्रकार", font=get_font(9), fill=(100, 100, 100))
        draw.text((180, 92), "P", font=get_font(12), fill=(0, 0, 0))
        
        draw.text((250, 80), "Country Code / देश कोड", font=get_font(9), fill=(100, 100, 100))
        draw.text((250, 92), "IND", font=get_font(12), fill=(0, 0, 0))
        
        draw.text((380, 80), "Passport No. / पासपोर्ट नं.", font=get_font(9), fill=(100, 100, 100))
        draw.text((380, 92), passport_num, font=get_font(16), fill=(139, 0, 0))
        
        draw.text((180, 120), "Surname / उपनाम", font=get_font(9), fill=(100, 100, 100))
        draw.text((180, 132), name.split()[1], font=get_font(14), fill=(0, 0, 0))
        
        draw.text((180, 160), "Given Names / दिया गया नाम", font=get_font(9), fill=(100, 100, 100))
        draw.text((180, 172), name.split()[0], font=get_font(14), fill=(0, 0, 0))
        
        draw.text((180, 200), "Nationality / राष्ट्रीयता", font=get_font(9), fill=(100, 100, 100))
        draw.text((180, 212), "INDIAN", font=get_font(12), fill=(0, 0, 0))
        
        draw.text((300, 200), "Sex / लिंग", font=get_font(9), fill=(100, 100, 100))
        draw.text((300, 212), gender, font=get_font(12), fill=(0, 0, 0))
        
        draw.text((180, 240), "Date of Birth / जन्म तिथि", font=get_font(9), fill=(100, 100, 100))
        draw.text((180, 252), dob, font=get_font(12), fill=(0, 0, 0))
        
        draw.text((300, 240), "Date of Expiry / समाप्ति तिथि", font=get_font(9), fill=(100, 100, 100))
        draw.text((300, 252), expiry, font=get_font(12), fill=(0, 0, 0))
        
        # Machine Readable Zone (MRZ) mock at bottom
        mrz_l1 = f"P<IND{name.split()[1]}<<{name.split()[0]}<<<<<<<<<<<<<<<<<<<<<"[:44]
        mrz_l2 = f"{passport_num}<{random.randint(0,9)}IND{dob.replace('/','')[4:]}{gender}{expiry.replace('/','')[4:]}<<<<<<<<<<<<<<<{random.randint(0,9)}"[:44]
        draw.text((40, 310), mrz_l1, font=get_font(12), fill=(50, 50, 50))
        draw.text((40, 330), mrz_l2, font=get_font(12), fill=(50, 50, 50))
        
        # Text and annotations
        full_text = f"REPUBLIC OF INDIA PASSPORT\nPassport No: {passport_num}\nSurname: {name.split()[1]}\nGiven Name: {name.split()[0]}\nNationality: INDIAN\nSex: {gender}\nDOB: {dob}\nExpiry: {expiry}"
        
        entities = []
        # Name
        n_p1 = name.split()[0]
        n_p2 = name.split()[1]
        # In the text, Surname and Given Name are separate, so let's match Surname and Given Name.
        s_start = full_text.find(n_p2)
        entities.append((s_start, s_start + len(n_p2), "NAME"))
        g_start = full_text.find(n_p1)
        entities.append((g_start, g_start + len(n_p1), "NAME"))
        
        dob_start = full_text.find(dob)
        entities.append((dob_start, dob_start + len(dob), "DOB"))
        
        pass_start = full_text.find(passport_num)
        entities.append((pass_start, pass_start + len(passport_num), "PASSPORT_NUMBER"))
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_bank_statement(self):
        # Data
        bank_name = random.choice(BANK_NAMES)
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        acc_num = "".join(random.choices("0123456789", k=12))
        ifsc = generate_random_ifsc(bank_name)
        date = generate_random_date()
        address = f"{random.randint(10, 999)}, {random.choice(STREETS)}, {random.choice(CITIES)}, Pin - {random.randint(110001, 700001)}"
        
        # Generate random transactions
        balance = random.uniform(20000.0, 150000.0)
        t1_amt = random.uniform(1000.0, 15000.0)
        t2_amt = random.uniform(500.0, 5000.0)
        t1_str = f"{t1_amt:.2f}"
        t2_str = f"{t2_amt:.2f}"
        bal_str = f"{balance:.2f}"
        
        # Build image (A4 style, taller)
        img = Image.new("RGB", (600, 800), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # Border
        draw.rectangle([(15, 15), (585, 785)], outline=(200, 200, 200), width=2)
        
        # Bank Header
        draw.rectangle([(15, 15), (585, 80)], fill=(20, 50, 100)) # Dark blue header banner
        draw.text((40, 30), bank_name.upper(), font=get_font(22), fill=(255, 255, 255))
        draw.text((430, 35), "ACCOUNT STATEMENT", font=get_font(12), fill=(220, 220, 255))
        
        # Account details
        draw.text((40, 110), f"Customer Name: {name}", font=get_font(14), fill=(0, 0, 0))
        draw.text((40, 135), f"Address: {address[:40]}", font=get_font(11), fill=(50, 50, 50))
        draw.text((40, 155), address[40:80], font=get_font(11), fill=(50, 50, 50))
        
        draw.text((380, 110), f"Statement Date: {date}", font=get_font(11), fill=(50, 50, 50))
        draw.text((380, 130), f"Account No: {acc_num}", font=get_font(12), fill=(0, 0, 0))
        draw.text((380, 150), f"IFSC Code: {ifsc}", font=get_font(12), fill=(0, 0, 0))
        
        # Account Summary box
        draw.rectangle([(40, 190), (560, 250)], outline=(100, 100, 100))
        draw.text((50, 200), "Current Balance:", font=get_font(12), fill=(50, 50, 50))
        draw.text((50, 220), f"INR {bal_str}", font=get_font(20), fill=(20, 50, 100))
        
        # Transactions Table Header
        draw.rectangle([(40, 280), (560, 310)], fill=(230, 235, 245))
        draw.text((50, 290), "Date", font=get_font(12), fill=(0, 0, 0))
        draw.text((150, 290), "Description", font=get_font(12), fill=(0, 0, 0))
        draw.text((380, 290), "Withdrawals", font=get_font(12), fill=(0, 0, 0))
        draw.text((480, 290), "Deposits", font=get_font(12), fill=(0, 0, 0))
        
        # Transaction 1
        draw.text((50, 330), date, font=get_font(11), fill=(50, 50, 50))
        draw.text((150, 330), "Salary Credits", font=get_font(11), fill=(50, 50, 50))
        draw.text((480, 330), f"{t1_str}", font=get_font(11), fill=(0, 100, 0))
        
        # Transaction 2
        draw.text((50, 360), date, font=get_font(11), fill=(50, 50, 50))
        draw.text((150, 360), "Utility Bill Payment", font=get_font(11), fill=(50, 50, 50))
        draw.text((380, 360), f"{t2_str}", font=get_font(11), fill=(100, 0, 0))
        
        # Lines in table
        draw.line([(40, 320), (560, 320)], fill=(200, 200, 200))
        draw.line([(40, 350), (560, 350)], fill=(200, 200, 200))
        draw.line([(40, 380), (560, 380)], fill=(200, 200, 200))
        
        # Footer
        draw.text((40, 750), "This is a computer generated bank statement. No signature required.", font=get_font(9), fill=(150, 150, 150))
        
        # Text and annotations
        full_text = f"{bank_name.upper()} ACCOUNT STATEMENT\nStatement Date: {date}\nAccount Holder: {name}\nAccount Number: {acc_num}\nIFSC Code: {ifsc}\nBalance: INR {bal_str}\nTransaction 1: {t1_str}\nTransaction 2: {t2_str}"
        
        entities = []
        n_start = full_text.find(name)
        entities.append((n_start, n_start + len(name), "NAME"))
        date_start = full_text.find(date)
        entities.append((date_start, date_start + len(date), "DATE"))
        acc_start = full_text.find(acc_num)
        entities.append((acc_start, acc_start + len(acc_num), "ACCOUNT_NUMBER"))
        ifsc_start = full_text.find(ifsc)
        entities.append((ifsc_start, ifsc_start + len(ifsc), "IFSC_CODE"))
        bal_start = full_text.find(bal_str)
        entities.append((bal_start, bal_start + len(bal_str), "AMOUNT"))
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_invoice(self):
        # Data
        seller = f"Tech Solutions Pvt Ltd"
        inv_num = f"INV-2026-{random.randint(1000, 9999)}"
        date = generate_random_date()
        due_date = generate_random_date()
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        address = f"{random.randint(10, 999)}, {random.choice(STREETS)}, {random.choice(CITIES)}, Pin - {random.randint(110001, 700001)}"
        
        # Items details
        item1 = random.choice(DESCRIPTIONS)
        price1 = round(random.uniform(500.0, 5000.0), 2)
        qty1 = random.randint(1, 3)
        total1 = round(price1 * qty1, 2)
        
        grand_total = round(total1, 2)
        gt_str = f"{grand_total:.2f}"
        
        # Build image
        img = Image.new("RGB", (600, 800), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # Top color line
        draw.rectangle([(0, 0), (600, 15)], fill=(220, 50, 50))
        
        # Header
        draw.text((40, 40), seller.upper(), font=get_font(18), fill=(30, 30, 30))
        draw.text((40, 65), "101, Business Hub, Mumbai, 400001", font=get_font(10), fill=(100, 100, 100))
        
        draw.text((430, 40), "INVOICE", font=get_font(26), fill=(220, 50, 50))
        
        # Invoice metadata
        draw.text((430, 90), f"Invoice #: {inv_num}", font=get_font(11), fill=(30, 30, 30))
        draw.text((430, 110), f"Date: {date}", font=get_font(11), fill=(30, 30, 30))
        draw.text((430, 130), f"Due Date: {due_date}", font=get_font(11), fill=(30, 30, 30))
        
        # Bill To
        draw.text((40, 130), "BILL TO:", font=get_font(12), fill=(100, 100, 100))
        draw.text((40, 150), name, font=get_font(14), fill=(0, 0, 0))
        draw.text((40, 170), address[:40], font=get_font(11), fill=(80, 80, 80))
        draw.text((40, 190), address[40:80], font=get_font(11), fill=(80, 80, 80))
        
        # Table Header
        draw.rectangle([(40, 240), (560, 270)], fill=(30, 30, 30))
        draw.text((50, 250), "Description", font=get_font(12), fill=(255, 255, 255))
        draw.text((320, 250), "Unit Price", font=get_font(12), fill=(255, 255, 255))
        draw.text((420, 250), "Qty", font=get_font(12), fill=(255, 255, 255))
        draw.text((500, 250), "Total", font=get_font(12), fill=(255, 255, 255))
        
        # Table Row 1
        draw.text((50, 290), item1[:28], font=get_font(11), fill=(50, 50, 50))
        draw.text((320, 290), f"{price1:.2f}", font=get_font(11), fill=(50, 50, 50))
        draw.text((420, 290), str(qty1), font=get_font(11), fill=(50, 50, 50))
        draw.text((500, 290), f"{total1:.2f}", font=get_font(11), fill=(50, 50, 50))
        
        draw.line([(40, 320), (560, 320)], fill=(200, 200, 200))
        
        # Total Box
        draw.text((380, 350), "Grand Total:", font=get_font(14), fill=(0, 0, 0))
        draw.text((480, 350), f"INR {gt_str}", font=get_font(16), fill=(220, 50, 50))
        
        # Footer
        draw.text((40, 740), "Thank you for your business!", font=get_font(12), fill=(100, 100, 100))
        
        # Text and annotations
        full_text = f"INVOICE\nSeller: {seller}\nInvoice Number: {inv_num}\nDate: {date}\nDue Date: {due_date}\nCustomer: {name}\nAddress: {address}\nItem 1: {item1} - Qty: {qty1} - Total: {total1:.2f}\nGrand Total: INR {gt_str}"
        
        entities = []
        n_start = full_text.find(name)
        entities.append((n_start, n_start + len(name), "NAME"))
        date_start = full_text.find(date)
        entities.append((date_start, date_start + len(date), "DATE"))
        inv_start = full_text.find(inv_num)
        entities.append((inv_start, inv_start + len(inv_num), "INVOICE_NUMBER"))
        total_start = full_text.find(gt_str)
        entities.append((total_start, total_start + len(gt_str), "AMOUNT"))
        addr_start = full_text.find(address)
        entities.append((addr_start, addr_start + len(address), "ADDRESS"))
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_utility_bill(self):
        # Data
        provider = random.choice(UTILITY_PROVIDERS)
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        cons_id = "".join(random.choices("0123456789", k=10))
        date = generate_random_date()
        amount = round(random.uniform(800.0, 6000.0), 2)
        amt_str = f"{amount:.2f}"
        address = f"{random.randint(10, 999)}, {random.choice(STREETS)}, {random.choice(CITIES)}, Pin - {random.randint(110001, 700001)}"
        
        # Build image
        img = Image.new("RGB", (600, 800), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        
        # Top banner
        draw.rectangle([(15, 15), (585, 90)], fill=(0, 120, 80)) # green banner
        draw.text((40, 35), provider.upper(), font=get_font(20), fill=(255, 255, 255))
        
        # Bill metadata
        draw.rectangle([(40, 120), (560, 200)], fill=(240, 245, 240), outline=(0, 120, 80))
        draw.text((60, 130), f"Consumer ID: {cons_id}", font=get_font(12), fill=(0, 0, 0))
        draw.text((60, 155), f"Consumer Name: {name}", font=get_font(12), fill=(0, 0, 0))
        draw.text((60, 175), f"Billing Address: {address[:45]}", font=get_font(10), fill=(50, 50, 50))
        
        draw.text((360, 130), f"Bill Date: {date}", font=get_font(11), fill=(50, 50, 50))
        draw.text((360, 155), f"Due Date: {date}", font=get_font(11), fill=(50, 50, 50)) # simplifying dates
        
        # Payment details box
        draw.rectangle([(40, 230), (560, 310)], fill=(255, 230, 230), outline=(150, 50, 50)) # red box
        draw.text((60, 245), "TOTAL AMOUNT DUE:", font=get_font(14), fill=(150, 50, 50))
        draw.text((60, 270), f"INR {amt_str}", font=get_font(24), fill=(150, 50, 50))
        
        # Charges breakdown
        draw.text((40, 350), "CHARGES BREAKDOWN:", font=get_font(12), fill=(100, 100, 100))
        draw.text((40, 380), "Fixed Charges", font=get_font(11), fill=(50, 50, 50))
        draw.text((480, 380), f"{(amount*0.2):.2f}", font=get_font(11), fill=(50, 50, 50))
        
        draw.text((40, 410), "Energy Charges (Units Consumed)", font=get_font(11), fill=(50, 50, 50))
        draw.text((480, 410), f"{(amount*0.7):.2f}", font=get_font(11), fill=(50, 50, 50))
        
        draw.text((40, 440), "Government Taxes & Cess", font=get_font(11), fill=(50, 50, 50))
        draw.text((480, 440), f"{(amount*0.1):.2f}", font=get_font(11), fill=(50, 50, 50))
        
        draw.line([(40, 470), (560, 470)], fill=(200, 200, 200))
        
        # Footer
        draw.text((40, 740), f"For support, contact: support@{provider.split()[0].lower()}.com", font=get_font(10), fill=(120, 120, 120))
        
        # Text and annotations
        full_text = f"{provider.upper()} UTILITY BILL\nBill Date: {date}\nConsumer ID: {cons_id}\nName: {name}\nAddress: {address}\nAmount Due: INR {amt_str}"
        
        entities = []
        n_start = full_text.find(name)
        entities.append((n_start, n_start + len(name), "NAME"))
        date_start = full_text.find(date)
        entities.append((date_start, date_start + len(date), "DATE"))
        amt_start = full_text.find(amt_str)
        entities.append((amt_start, amt_start + len(amt_str), "AMOUNT"))
        addr_start = full_text.find(address)
        entities.append((addr_start, addr_start + len(address), "ADDRESS"))
        
        # Treat consumer ID as ACCOUNT_NUMBER
        cons_start = full_text.find(cons_id)
        entities.append((cons_start, cons_start + len(cons_id), "ACCOUNT_NUMBER"))
        
        self.save_ner_annotation(full_text, entities)
        return img, full_text

    def generate_dataset(self, num_train_per_class=30, num_val_per_class=10):
        generators = {
            "AADHAAR_CARD": self.generate_aadhaar_card,
            "PAN_CARD": self.generate_pan_card,
            "DRIVING_LICENSE": self.generate_driving_license,
            "PASSPORT": self.generate_passport,
            "BANK_STATEMENT": self.generate_bank_statement,
            "INVOICE": self.generate_invoice,
            "UTILITY_BILL": self.generate_utility_bill
        }
        
        splits = {"train": num_train_per_class, "val": num_val_per_class}
        
        ner_annotations = {"train": [], "val": []}
        
        for split, count in splits.items():
            split_dir = os.path.join(config.CLASSIFIER_DATA_DIR, split)
            os.makedirs(split_dir, exist_ok=True)
            
            for cls_name in config.CLASSES:
                class_dir = os.path.join(split_dir, cls_name)
                os.makedirs(class_dir, exist_ok=True)
                
            print(f"Generating {split} dataset...")
            for cls_name, gen_func in generators.items():
                print(f"  Generating {cls_name} ({count} samples)...")
                for i in range(count):
                    # Reset internal annotation container for current generation
                    current_len = len(self.ner_dataset)
                    
                    img, text_content = gen_func()
                    
                    # Apply random distortions
                    distorted_img, rotation_angle = apply_image_distortions(img, max_rotation=12)
                    
                    # Save image
                    img_name = f"{cls_name.lower()}_{i:03d}.png"
                    img_path = os.path.join(split_dir, cls_name, img_name)
                    distorted_img.save(img_path)
                    
                    # Save corresponding ground truth text
                    txt_path = os.path.join(split_dir, cls_name, f"{cls_name.lower()}_{i:03d}.txt")
                    with open(txt_path, "w", encoding="utf-8") as f:
                        f.write(text_content)
                    
                    # Pull annotations added by the generator function
                    new_annotations = self.ner_dataset[current_len:]
                    # Associate image name with annotation
                    for ann in new_annotations:
                        ann["image_name"] = img_name
                        ann["class"] = cls_name
                        ner_annotations[split].append(ann)
        
        # Save NER annotations to JSON files
        for split in ["train", "val"]:
            ner_file = os.path.join(config.NER_DATA_DIR, f"ner_{split}.json")
            with open(ner_file, "w", encoding="utf-8") as f:
                json.dump(ner_annotations[split], f, indent=2, ensure_ascii=False)
            print(f"Saved {split} NER annotations to {ner_file}")

if __name__ == "__main__":
    generator = SyntheticGenerator()
    # Let's generate 40 training and 10 validation samples per class
    generator.generate_dataset(num_train_per_class=50, num_val_per_class=20)
    print("Dataset generation completed!")
