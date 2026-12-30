# SahiVibhag 2.0 — Demonstration Guide

Use these non-sensitive sample inputs to demonstrate every feature end-to-end:

1. **Hindi (Devanagari) → Railways:**  
   `मेरे क्षेत्र में रेलवे स्टेशन पर पानी की व्यवस्था नहीं है और नई ट्रेन सेवा शुरू करने की आवश्यकता है।`
2. **Punjabi (Gurmukhi) → Agriculture:**  
   `ਕਿਸਾਨਾਂ ਦੀ ਆਮਦਨ ਵਧਾਉਣ ਲਈ ਫ਼ਸਲਾਂ ਦੀ ਖ਼ਰੀਦ ਅਤੇ ਬੀਜ ਸਬਸਿਡੀ ਦੀ ਨਵੀਂ ਯੋਜਨਾ ਲਾਗੂ ਕੀਤੀ ਜਾਵੇਗੀ।`
3. **Hinglish (Roman Hindi) → Road Transport:**  
   `Mere gaon mein sadak ki halat bahut kharab hai aur rajmarg par gaddhe hain.`
4. **Roman Punjabi → Agriculture:**  
   `Sade pind de kisanon nu faslan di kharid te sinchai lai beej subsidy chahidi hai.`
5. **Voice Input (Chrome / Edge):** Switch to **Speak Complaint (Voice)**, pick `hi-IN` or `pa-IN`, speak, click **Stop**, review/edit transcript, then click **Classify & Explain**.
6. **Explainable AI:** Toggle **Support / Oppose**, **Top Words**, **Top Phrases**, and **Show Technical Details & Verification** to inspect exact `ComplementNB` reconstruction error (`~0.0`).
7. **Complaint Letter Generator:** Choose **English / Hindi / Punjabi**, optionally fill applicant placeholders, click **Generate Complaint Letter**, edit, then test **Copy Letter**, **Download PDF**, and **Print / Save PDF**.
8. **Feedback & Admin Dashboard:** Submit anonymous feedback (`Yes` / `No`), open **Admin / Active Learning**, enter your local `SAHIVIBHAG_ADMIN_TOKEN`, review pending items, inspect uncertainty queue, and view the Model Registry.
