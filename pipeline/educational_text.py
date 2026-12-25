"""
Educational expansions for raw radiologist dictation labels.
Each key is a normalized (lowercased, stripped) version of the original sentence.
The value is the educational text spoken aloud and shown as a caption.
"""

EDUCATIONAL = {
    # ── Heart size ────────────────────────────────────────────────────────────
    "cardiomegaly": (
        "Cardiomegaly is present. The heart appears enlarged, with a cardiothoracic ratio "
        "greater than 0.5 on a PA chest X-ray. This can indicate heart failure, "
        "cardiomyopathy, or pericardial effusion."
    ),
    "prominent heart.": (
        "The heart appears prominent in size. On a chest X-ray, a prominent heart "
        "may suggest early cardiomegaly or a technical factor such as an AP projection, "
        "which magnifies the cardiac silhouette."
    ),
    "mildly enlarged heart.": (
        "The heart is mildly enlarged. Mild cardiomegaly can be an early sign of "
        "cardiac dysfunction and warrants clinical correlation."
    ),
    "enlarged heart.": (
        "The heart is enlarged. Cardiomegaly on chest X-ray is defined by a "
        "cardiothoracic ratio exceeding 0.5 and may reflect volume overload or "
        "myocardial disease."
    ),
    "enlarged heart, which obscures the left lung base.": (
        "The enlarged heart is obscuring the left lung base. When the cardiac silhouette "
        "is very large, it can hide pathology at the left base, such as effusion or "
        "consolidation, making interpretation more challenging."
    ),
    "normal heart size.": (
        "The heart is normal in size. A normal cardiothoracic ratio is less than 0.5 "
        "on a PA projection, indicating no cardiomegaly."
    ),
    "normal heart.": (
        "The heart appears normal in size and contour. No cardiomegaly is identified."
    ),
    "normal heart and mediastinum.": (
        "The heart and mediastinum are within normal limits. The cardiac silhouette "
        "is not enlarged, and the mediastinal contours are sharp and well-defined."
    ),
    "normal, heart and mediastinum.": (
        "The heart and mediastinum are within normal limits. No enlargement or "
        "mediastinal widening is identified."
    ),
    "heart appears normal in size.": (
        "The heart appears normal in size. The cardiothoracic ratio is within "
        "the normal range of less than 0.5 on a PA view."
    ),
    "slightly prominent heart.": (
        "The heart is slightly prominent. This may be a normal variant on an AP "
        "projection or may represent early cardiomegaly requiring follow-up."
    ),
    "the heart is enlarged and obscures the left base.": (
        "The enlarged heart is obscuring the left lung base. Significant cardiomegaly "
        "can mask underlying consolidation or pleural effusion at the left base."
    ),
    "prominent heart with haziness of the lower lungs bilaterally, which could represent pulmonary congestion.": (
        "There is a prominent heart with bilateral lower lung haziness, suggesting "
        "pulmonary congestion. This pattern is classic for congestive heart failure, "
        "where elevated pulmonary venous pressure causes fluid redistribution."
    ),

    # ── Lungs – normal ────────────────────────────────────────────────────────
    "normal lungs.": (
        "The lungs appear normal. Both lung fields are clear with no evidence of "
        "consolidation, effusion, or pneumothorax."
    ),
    "the lungs are clear.": (
        "The lungs are clear bilaterally. No focal opacity, consolidation, or "
        "pleural effusion is identified."
    ),
    "lungs are clear.": (
        "The lungs are clear. Both lung fields show normal aeration with no "
        "pathological opacities."
    ),
    "lungs clear as visualized.": (
        "The visualized portions of the lungs are clear. Note that incomplete "
        "inclusion of the lung fields limits full assessment."
    ),
    "lungs are clear as visualized.": (
        "The lungs are clear in the visualized portions. Incomplete field of view "
        "means peripheral or basal pathology may not be fully assessed."
    ),
    "heart and lungs are clear.": (
        "Both the heart and lungs appear clear and within normal limits. "
        "No acute cardiopulmonary process is identified."
    ),
    "the lungs are normal.": (
        "The lungs are normal in appearance. Both lung fields are well-aerated "
        "with no focal abnormality."
    ),
    "lungs are normal.": (
        "The lungs appear normal. No consolidation, effusion, or pneumothorax is seen."
    ),
    "lungs appear normal.": (
        "The lungs appear normal. Both lung fields are clear with no acute findings."
    ),
    "visualized lungs are clear.": (
        "The visualized portions of the lungs are clear. Incomplete inclusion "
        "of the lung bases limits full evaluation."
    ),
    "visualized portions are normal.": (
        "The visualized lung portions appear normal. Incomplete field coverage "
        "should be noted as a limitation."
    ),
    "normal heart and mediastinum normal lungs.": (
        "The heart, mediastinum, and lungs are all within normal limits. "
        "This is a normal chest X-ray with no acute findings."
    ),

    # ── Lungs – abnormal ─────────────────────────────────────────────────────
    "lung opacity": (
        "A lung opacity is present. Opacities on chest X-ray can represent "
        "consolidation from pneumonia, atelectasis, pulmonary edema, or mass. "
        "The pattern and distribution help narrow the differential diagnosis."
    ),
    "pneumonia": (
        "Findings are consistent with pneumonia. Pneumonia typically appears as "
        "a focal airspace consolidation, often with air bronchograms. "
        "Look for lobar or segmental distribution to identify the affected lobe."
    ),
    "atelectasis": (
        "Atelectasis is present, indicating partial or complete lung collapse. "
        "On X-ray, this appears as increased opacity with volume loss, "
        "including displacement of fissures, hilum, or mediastinum toward the affected side."
    ),
    "edema": (
        "Pulmonary edema is present. This appears as bilateral perihilar haziness, "
        "Kerley B lines, and vascular redistribution. It is commonly caused by "
        "left heart failure leading to elevated pulmonary venous pressure."
    ),
    "effusion": (
        "A pleural effusion is present. Fluid in the pleural space appears as "
        "blunting of the costophrenic angle on upright X-ray. Large effusions "
        "cause opacification of the hemithorax with mediastinal shift away."
    ),
    "pneumothorax": (
        "A pneumothorax is present. Air in the pleural space causes the lung to "
        "collapse away from the chest wall. Look for a visible pleural line with "
        "absent lung markings beyond it. Tension pneumothorax is a medical emergency."
    ),
    "low lung volumes.": (
        "Low lung volumes are present. This is often due to poor inspiratory effort, "
        "pain, or neuromuscular weakness. It can accentuate the cardiac silhouette "
        "and mimic cardiomegaly."
    ),
    "very low lung volumes.": (
        "Very low lung volumes are noted. Severely reduced lung volumes can cause "
        "crowding of bronchovascular markings and make interpretation difficult."
    ),
    "the lungs appear hyper-inflated.": (
        "The lungs appear hyper-inflated. Hyperinflation is characterized by "
        "flattened diaphragms and increased AP diameter, commonly seen in COPD "
        "or asthma due to air trapping."
    ),
    "hyper-inflated lungs.": (
        "Hyper-inflated lungs are present. This finding suggests obstructive lung "
        "disease such as COPD, with air trapping causing increased lung volumes."
    ),
    "hyper inflated lungs.": (
        "Hyper-inflated lungs are present, suggesting obstructive lung disease "
        "with air trapping, commonly seen in COPD or severe asthma."
    ),
    "lungs hyper-inflated.": (
        "The lungs are hyper-inflated. Flattened diaphragms and increased "
        "retrosternal airspace are classic signs of obstructive lung disease."
    ),
    "lungs may be hyper-inflated.": (
        "The lungs may be hyper-inflated. Borderline hyperinflation can be seen "
        "in early COPD or in patients with a deep inspiratory effort."
    ),
    "suspected hyperinflated lungs.": (
        "Hyperinflation is suspected. This finding warrants clinical correlation "
        "for underlying obstructive airway disease."
    ),
    "the lungs appear hyper-inflated and there appear to be slightly increased interstitial markings.": (
        "The lungs appear hyper-inflated with increased interstitial markings. "
        "This combination suggests obstructive lung disease with possible "
        "superimposed interstitial changes."
    ),
    "lungs are of low volumes.": (
        "The lungs are of low volumes. Reduced lung volumes can be due to "
        "poor inspiratory effort, pleural disease, or neuromuscular weakness."
    ),
    "lungs are hazy.": (
        "The lungs appear hazy. Diffuse haziness can indicate pulmonary edema, "
        "bilateral pneumonia, or diffuse interstitial lung disease."
    ),
    "generalized haziness of the lungs.": (
        "There is generalized haziness of the lungs. This diffuse pattern "
        "suggests pulmonary edema, bilateral infection, or diffuse alveolar damage."
    ),
    "diffuse haziness of the lungs with basilar predominance.": (
        "There is diffuse lung haziness with basilar predominance. This pattern "
        "is classic for pulmonary edema, where fluid accumulates preferentially "
        "in the dependent lower lung zones."
    ),
    "the lungs appear congested.": (
        "The lungs appear congested. Pulmonary congestion reflects elevated "
        "pulmonary venous pressure, typically from left heart failure, causing "
        "vascular engorgement and interstitial edema."
    ),
    "lungs appear congested.": (
        "The lungs appear congested, suggesting elevated pulmonary venous pressure. "
        "This is an early sign of congestive heart failure."
    ),
    "the lungs appear congested with generalized haziness.": (
        "The lungs appear congested with generalized haziness. This pattern "
        "is consistent with moderate to severe pulmonary edema from heart failure."
    ),
    "lung volume loss.": (
        "Lung volume loss is present. This can result from atelectasis, "
        "fibrosis, or post-surgical changes, and appears as ipsilateral "
        "shift of mediastinal structures."
    ),

    # ── Aorta / mediastinum ───────────────────────────────────────────────────
    "normal mediastinum.": (
        "The mediastinum is normal in width and contour. A widened mediastinum "
        "on chest X-ray can suggest aortic dissection, lymphadenopathy, or mass."
    ),
    "aortic calcifications.": (
        "Aortic calcifications are present. Calcification of the aortic wall "
        "indicates atherosclerosis and is a marker of cardiovascular risk. "
        "It appears as a dense white line along the aortic contour."
    ),
    "prominent aortic knob.": (
        "The aortic knob is prominent. The aortic knob is the visible portion "
        "of the aortic arch on PA X-ray. Prominence may indicate aortic "
        "unfolding from hypertension or atherosclerosis."
    ),
    "prominent aorta.": (
        "The aorta appears prominent. This may reflect aortic unfolding or "
        "dilatation, commonly associated with hypertension or atherosclerosis."
    ),
    "tortuous aorta.": (
        "The aorta is tortuous. A tortuous aorta is a common finding in older "
        "patients with hypertension, reflecting loss of aortic wall elasticity."
    ),
    "tortuous calcific aorta.": (
        "The aorta is tortuous and calcified. This combination indicates "
        "significant atherosclerosis and is associated with increased "
        "cardiovascular risk."
    ),
    "slight tortuous aorta.": (
        "The aorta is slightly tortuous. Mild aortic tortuosity is a common "
        "age-related finding associated with hypertension."
    ),
    "slightly tortuous aorta.": (
        "The aorta is slightly tortuous, a common finding in older patients "
        "with hypertension or atherosclerosis."
    ),
    "dense aortic calcifications.": (
        "Dense aortic calcifications are present, indicating advanced "
        "atherosclerosis of the aortic wall."
    ),
    "aortic arch calcifications.": (
        "Calcifications are seen in the aortic arch, indicating atherosclerosis. "
        "This is a common incidental finding in older patients."
    ),
    "aorta calcifications.": (
        "Aortic calcifications are present, reflecting atherosclerotic disease "
        "of the aortic wall."
    ),
    "faint aortic calcifications.": (
        "Faint aortic calcifications are noted. Even subtle calcification "
        "indicates early atherosclerosis of the aortic wall."
    ),
    "cephalization of vessels.": (
        "Cephalization of pulmonary vessels is present. This refers to "
        "redistribution of blood flow to the upper lung zones, an early "
        "sign of elevated pulmonary venous pressure from left heart failure."
    ),
    "prominent pulmonary vasculature.": (
        "The pulmonary vasculature is prominent. Engorged pulmonary vessels "
        "suggest increased pulmonary blood flow or elevated pulmonary venous "
        "pressure, as seen in heart failure or left-to-right shunts."
    ),
    "prominent pulmonary vessels.": (
        "The pulmonary vessels are prominent. This finding suggests pulmonary "
        "venous hypertension or increased pulmonary blood flow."
    ),
    "prominent pulmonary vasculature.": (
        "Prominent pulmonary vasculature is noted. This is an early radiographic "
        "sign of pulmonary venous hypertension in congestive heart failure."
    ),
    "kerley b lines.": (
        "Kerley B lines are present. These are short horizontal lines at the "
        "lung periphery representing thickened interlobular septa from "
        "interstitial edema. They are a classic sign of pulmonary venous hypertension."
    ),
    "kerley b lines on the right.": (
        "Kerley B lines are seen on the right. These horizontal peripheral lines "
        "indicate interstitial edema from elevated pulmonary venous pressure."
    ),
    "kerley b lines at the left lung base.": (
        "Kerley B lines are present at the left lung base, indicating interstitial "
        "edema. This is a classic sign of early pulmonary venous hypertension."
    ),
    "azygous fissure with prominent azygous vein.": (
        "An azygous fissure with a prominent azygous vein is present. "
        "The azygous fissure is a normal variant. A prominent azygous vein "
        "can indicate elevated central venous pressure or right heart failure."
    ),
    "there is an azygous fissure.": (
        "An azygous fissure is present. This is a normal anatomical variant "
        "where the azygous vein creates an accessory fissure in the right upper lobe."
    ),
    "azygous fissure is present.": (
        "An azygous fissure is identified. This is a normal variant caused by "
        "the azygous vein indenting the right upper lobe pleura."
    ),
    "azygous fissure in the right upper lung.": (
        "An azygous fissure is seen in the right upper lung. This is a normal "
        "anatomical variant and not a pathological finding."
    ),
    "azygos fissure with the azygos vein.": (
        "An azygos fissure with the azygos vein is present. This is a normal "
        "variant where the azygos vein creates an accessory fissure."
    ),

    # ── Devices / hardware ────────────────────────────────────────────────────
    "sternotomy wires.": (
        "Sternotomy wires are present, indicating prior open heart surgery. "
        "These metallic wires are used to close the sternum after cardiac surgery "
        "and are a permanent finding on subsequent chest X-rays."
    ),
    "sternotomy wires and mediastinal clips.": (
        "Sternotomy wires and mediastinal clips are present, indicating prior "
        "cardiac surgery. Clips are used for hemostasis during the procedure."
    ),
    "sternotomy wires with cardiac clips.": (
        "Sternotomy wires and cardiac clips are present from prior cardiac surgery. "
        "These are expected post-operative findings."
    ),
    "sternotomy wires and cardiac clips.": (
        "Sternotomy wires and cardiac clips are identified, consistent with "
        "prior open heart surgery."
    ),
    "cardiac clips.": (
        "Cardiac clips are present from prior cardiac surgery. These small "
        "metallic clips are used for hemostasis during cardiac procedures."
    ),
    "cardiac valve replacement.": (
        "A cardiac valve replacement is present. Prosthetic heart valves appear "
        "as radiopaque rings or discs on chest X-ray, depending on the valve type."
    ),
    "prosthetic heart valve.": (
        "A prosthetic heart valve is identified. Mechanical valves appear as "
        "dense metallic structures, while bioprosthetic valves may be less visible."
    ),
    "left-sided cardiac pacer with leads projecting over the right atrium and ventricle.": (
        "A left-sided cardiac pacemaker is present with leads in the right atrium "
        "and right ventricle. On X-ray, verify lead position: the atrial lead "
        "should project over the right atrial appendage and the ventricular lead "
        "over the right ventricular apex."
    ),
    "left sided cardiac pacer with leads projecting over the right atrium and ventricle.": (
        "A left-sided cardiac pacemaker is present with leads in the right atrium "
        "and right ventricle. Correct lead positioning is important to confirm "
        "on every post-procedure chest X-ray."
    ),
    "left-sided cardiac defibrillator with leads projecting over the right atrium and ventricle.": (
        "A left-sided implantable cardioverter-defibrillator is present. "
        "ICD leads are thicker than pacemaker leads due to the defibrillation coil, "
        "which appears as a dense segment along the lead."
    ),
    "left-sided cardiac defibrillator with leads projecting over the right ventricle.": (
        "A left-sided ICD is present with a lead in the right ventricle. "
        "The defibrillation coil is visible as a dense segment on the ventricular lead."
    ),
    "left-sided cardiac defibrillator with lead in the right ventricle.": (
        "A left-sided ICD with a right ventricular lead is present. "
        "ICDs are used in patients at high risk for life-threatening arrhythmias."
    ),
    "left-sided cardiac defibrillator with lead projecting over the right ventricle.": (
        "A left-sided ICD lead projects over the right ventricle. "
        "Confirm the lead tip is at the right ventricular apex."
    ),
    "left-sided cardiac defibrillator with leads in the right atrium and ventricle.": (
        "A left-sided dual-chamber ICD is present with leads in both the right "
        "atrium and right ventricle."
    ),
    "right-sided cardiac pacer with leads projecting over the right atrium and ventricle.": (
        "A right-sided cardiac pacemaker is present. Right-sided pacemakers are "
        "less common and may be placed due to vascular anomalies or prior "
        "left-sided device complications."
    ),
    "right sided cardiac pacer with leads projecting over the right atrium.": (
        "A right-sided cardiac pacemaker lead projects over the right atrium. "
        "Confirm appropriate positioning of the atrial lead."
    ),
    "left-sided cardiac pacer with leads in the right atrium and ventricle.": (
        "A left-sided dual-chamber pacemaker is present with leads in the "
        "right atrium and right ventricle."
    ),
    "left sided cardiac pacer with lead in the left ventricle.": (
        "A left-sided cardiac pacemaker lead is in the left ventricle. "
        "This may represent a cardiac resynchronization therapy device "
        "with a coronary sinus lead for biventricular pacing."
    ),
    "left sided cardiac pacer with lead in right ventricle.": (
        "A left-sided pacemaker with a right ventricular lead is present. "
        "The lead tip should be at the right ventricular apex."
    ),
    "left-sided cardiac pacer/defibrillator with leads projecting over the right atrium and ventricle and coronary sinus. normal heart size.": (
        "A left-sided cardiac resynchronization therapy defibrillator is present "
        "with leads in the right atrium, right ventricle, and coronary sinus. "
        "CRT devices are used in heart failure with dyssynchrony. The heart size is normal."
    ),
    "left sided cardiac pacer with leads projecting over the right atrium, ventricle and coronary sinus.": (
        "A cardiac resynchronization therapy pacemaker is present with leads "
        "in the right atrium, right ventricle, and coronary sinus for biventricular pacing."
    ),
    "left sided pacer with leads projecting over the right atrium and coronary sinus.": (
        "A CRT pacemaker lead is in the coronary sinus, used for left ventricular "
        "pacing in cardiac resynchronization therapy."
    ),
    "left-sided ij line with its tip in the superior vena cava.": (
        "A left-sided internal jugular central venous catheter is present with "
        "its tip in the superior vena cava. Ideal CVC tip position is at the "
        "cavoatrial junction or lower SVC."
    ),
    "right-sided chest port with its tip in the superior vena cava.": (
        "A right-sided chest port is present with its tip in the superior vena cava. "
        "Port tips should be positioned at the cavoatrial junction for optimal function."
    ),
    "left sided chestport with its tip in the superior vena ceva. promiment heart.": (
        "A left-sided chest port tip is in the superior vena cava, and the heart "
        "appears prominent. Verify port tip position at the cavoatrial junction."
    ),
    "right sided chest port with its tip in the superior vena cava.": (
        "A right-sided chest port tip is in the superior vena cava. "
        "This is an acceptable position for a central venous access device."
    ),
    "right sided dual-lumen catheter with its tips at the cavoatrial junction.": (
        "A right-sided dual-lumen catheter tip is at the cavoatrial junction. "
        "This is the ideal position for central venous catheters."
    ),
    "left sided chest port with its tip in the superior vena cava.": (
        "A left-sided chest port tip is in the superior vena cava, "
        "an acceptable position for central venous access."
    ),
    "partially visualized harrington rods.": (
        "Partially visualized Harrington rods are present. These are spinal "
        "instrumentation devices used for scoliosis correction and are an "
        "incidental finding on chest X-ray."
    ),

}
