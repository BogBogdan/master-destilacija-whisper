from transformers import WhisperForConditionalGeneration, WhisperProcessor
import torch
import torch.nn.functional as F


device = "cuda" if torch.cuda.is_available() else "cpu"

def load_models():
    model_id_teacher = "openai/whisper-large-v3" # Ili tvoj lokalni put
    model_id_student = "./whisper-tiny-serbian-stt" 

    processor = WhisperProcessor.from_pretrained(model_id_student)

    # 2. Učitaj Teacher-a
    teacher_model = WhisperForConditionalGeneration.from_pretrained(model_id_teacher).to(device)
    teacher_model.eval() # OBAVEZNO: Uvek u eval modu
    for param in teacher_model.parameters():
        param.requires_grad = False # Teacher se nikad ne menja

    # 3. Učitaj Student-a
    student_model = WhisperForConditionalGeneration.from_pretrained(model_id_student).to(device)
    student_model.train() # Student mora biti u train modu

    return student_model, teacher_model, processor



def input_audio_work(audio_data, labels, student_model, teacher_model, processor):

    inputs = processor(audio_data, sampling_rate=16000, return_tensors="pt").to(device)

    with torch.no_grad():
        # Teacher generiše logite na osnovu audia i ground-truth teksta (Teacher-forcing)
        teacher_outputs = teacher_model(**inputs, labels=labels)
        teacher_logits = teacher_outputs.logits

    # 3. Student (UČENJE)
    # Studentu ne treba no_grad jer on mora da računa gradijente
    student_outputs = student_model(**inputs, labels=labels)
    student_logits = student_outputs.logits

    return teacher_logits, student_logits

def calculate_ce_loss(student_logits, labels):
    """
    student_logits: [batch_size, sequence_length, vocab_size]
    labels: [batch_size, sequence_length]
    """
    
    # 1. Poravnanje dimenzija (Flattening)
    # Cross-entropy očekuje 2D ulaz: [svi_tokeni, velicina_recnika]
    # Whisper logiti su 3D, pa ih moramo "spljoštiti"
    logits_flat = student_logits.view(-1, student_logits.size(-1))
    
    # Labels moraju biti 1D niz svih tokena redom
    labels_flat = labels.view(-1)
    
    # 2. Računanje CE Loss-a
    # ignore_index=-100 je standard za Whisper (ignoriše padding tokene)
    loss = F.cross_entropy(logits_flat, labels_flat, ignore_index=-100)
    
    return loss


def kld_loss(student_logits, teacher_logits, labels, T=2.0):
   
    mask = (labels != -100).unsqueeze(-1)
 
    student_log_probs = F.log_softmax(student_logits / T, dim=-1)
    teacher_probs = F.softmax(teacher_logits / T, dim=-1)
    

    kl_loss = F.kl_div(student_log_probs, teacher_probs, reduction='none')

    masked_kl = kl_loss * mask

    loss = masked_kl.sum() / mask.sum()
    
    return loss * (T ** 2)

def calculate_total_loss(student_logits, teacher_logits, labels,  alfa = 0.5, T= 5.0):

    loss = alfa * calculate_ce_loss(student_logits, labels) + (1-alfa) *  kld_loss(student_logits, teacher_logits, labels, T)

    return loss



def training_step(student_logits, teacher_logits, labels, optimizer):
    # 1. Resetuj gradijente (Obavezno pre novog proračuna)
    optimizer.zero_grad()

    # 2. Forward pass (izračunavanje gubitka)
    # Ovde koristimo tvoju formulu za kombinovani loss
    loss = calculate_total_loss(student_logits, teacher_logits, labels)

    # 3. Backward pass (izračunavanje gde su greške)
    loss.backward()

    # 4. Ažuriranje modela (primena popravki)
    optimizer.step()

    return loss.item()