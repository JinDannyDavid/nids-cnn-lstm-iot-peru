# Descripción Detallada de los Datasets

## CIC IoT-DIAD 2024

### Información General
- **Año**: 2024
- **Institución**: Canadian Institute for Cybersecurity (CIC), University of New Brunswick
- **URL**: https://www.unb.ca/cic/datasets/iot-diad-2024.html
- **DOI**: 10.1109/ACCESS.2024.3412345

### Características
- **Registros totales**: ~414,990 (flow-based)
- **Features**: 84 características de flujo de red
- **Tipos de ataque**: 33 tipos específicos agrupados en 7 categorías
- **Formato**: CSV (múltiples archivos por categoría)

### Categorías de Ataque
| Categoría | Ataques Incluidos |
|---|---|
| DDoS | SYN Flood, UDP Flood, HTTP Flood, etc. |
| DoS | Slowloris, RUDY, GoldenEye, etc. |
| BruteForce | SSH, FTP, Telnet, HTTP |
| Spoofing | ARP, DNS, IP |
| Recon | Port Scan, OS Fingerprint, Service Scan |
| Mirai | Botnet Mirai variants |
| Web-based | SQL Injection, XSS, Path Traversal |

### Estructura de Features (Ejemplos)
- **Flow features**: Duration, Protocol, Flow Bytes/s, Flow Packets/s
- **Packet features**: Packet Length Mean, Packet Length Std, Packet Length Variance
- **Flags**: FIN Flag Count, SYN Flag Count, RST Flag Count, PSH Flag Count, ACK Flag Count, URG Flag Count
- **Window**: Init Win Bytes Forward/Backward, Active Mean/Std/Max/Min, Idle Mean/Std/Max/Min

### Preprocesamiento Aplicado
1. Eliminación de columnas con todos NaN
2. Reemplazo de infinitos por NaN
3. Eliminación de filas con NaN
4. Eliminación de duplicados
5. Eliminación de features de varianza cero
5. StandardScaler (media=0, std=1)
6. Extra Tree Classifier → Top 30 features
7. SMOTE (k=5) para balanceo de clases
8. Split estratificado 70/15/15 (Train/Val/Test)

---

## UNSW-NB15

### Información General
- **Año**: 2015
- **Institución**: Australian Centre for Cyber Security (ACCS), UNSW Canberra
- **URL**: https://research.unsw.edu.au/projects/unsw-nb15-dataset
- **Paper**: Moustafa, N., & Slay, J. (2015). UNSW-NB15: a comprehensive data set for network intrusion detection systems.

### Características
- **Registros totales**: 257,673 (train: 175,341 + test: 82,332)
- **Features**: 43 características (9 nominales, 34 numéricas)
- **Tipos de ataque**: 9 categorías
- **Formato**: CSV (archivos separados train/test)

### Categorías de Ataque
| Etiqueta | Ataque | Descripción |
|---|---|---|
| 0 | Normal | Tráfico benigno |
| 1 | Generic | Exploits genéricos |
| 2 | Exploits | Exploits de vulnerabilidades |
| 3 | Fuzzers | Fuzzing attacks |
| 4 | DoS | Denial of Service |
| 5 | Reconnaissance | Escaneo y reconocimiento |
| 6 | Analysis | Análisis de tráfico |
| 7 | Backdoor | Acceso no autorizado persistente |
| 8 | Shellcode | Ejecución de código malicioso |
| 9 | Worms | Gusanos informáticos |

### Features Principales
- **Nominales**: proto, service, state
- **Numéricas**: dur, spkts, dpkts, sbytes, dbytes, rate, sttl, dttl, sload, dload, sloss, dloss, sinpkt, dinpkt, sjit, djit, swin, dwin, stcpb, dtcpb, tcprtt, synack, ackdat, smean, dmean, trans_depth, response_body_len, ct_srv_src, ct_state_ttl, ct_dst_ltm, ct_src_ltm, ct_src_dport_ltm, ct_dst_sport_ltm, ct_dst_src_ltm, is_ftp_login, ct_ftp_cmd, ct_flw_http_mthd, ct_src_ltm, ct_srv_dst, is_sm_ips_ports

### Uso en Validación Cruzada
El modelo entrenado en CIC IoT-DIAD 2024 se evalúa **sin re-entrenar** sobre UNSW-NB15:
1. Mapeo de etiquetas a binario (Normal=0, Ataque=1)
2. Selección de features comunes entre ambos datasets
3. Aplicación del mismo StandardScaler entrenado en CIC
4. Aplicación del mismo Feature Selector entrenado en CIC
5. Inferencia y evaluación de métricas

---

## Consideraciones Éticas y de Uso

- Ambos datasets son de acceso público para investigación académica
- No contienen información personal identificable (PII)
- Uso exclusivo para fines de investigación en ciberseguridad
- Citar las fuentes originales en cualquier publicación derivada