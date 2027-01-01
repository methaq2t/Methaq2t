EBH-LSB — Hiding a secret, encrypted message in an image with a block-based method
Paper: Hiding_Secret_Encrypted_Message_EBH-LSB.docx (Word).
Requirements: Python 3.10+, numpy, opencv-python, scipy, matplotlib, cryptography.
The images and steganalysis helpers come from ../block_stego/RB-LSB_package.
A wrong password, a clean image or a damaged stego image raises ValueError (the GCM tag fails).
Lossless compression of the message before it is hidden (RB-LSB tool and robust layer).
Why it helps: a text message is redundant. Arabic letters take 2 bytes each in
UTF-8, and words, endings and spaces repeat. Removing that redundancy before
hiding means fewer bytes to hide, so a long message fits in a smaller image, or
the same image is changed less (smaller depth k, higher PSNR).
How it works, in two steps that are both exactly reversible:
Character coding. "ar1" writes each character in one byte using the
Windows Arabic code page (cp1256), which holds the Arabic letters,
diacritics, Arabic punctuation and all of ASCII. A character outside it
(an Arabic-Indic digit, an emoji ...) is written as the byte 0x00 followed
by its UTF-8 bytes. Plain UTF-8 ("utf8") is the other option.
Compression. DEFLATE (LZ77 + Huffman, as in ZIP), LZMA2 (as in 7-Zip/xz)
or BZIP2 (Burrows-Wheeler). Each finds repeated strings and gives frequent
pack() tries every combination and keeps the shortest result. If nothing beats
plain UTF-8 (very short messages), the message is stored as plain UTF-8, the
format of the earlier versions, so old stego images still open.
Packed format: MAGIC (2 bytes) | mode (1 byte: coding 16 + compressor) | body
The mode byte tells the receiver how to undo both steps; no setting is needed.
Compression is applied BEFORE encryption: encrypted bytes look random and
cannot be compressed afterwards.
