"""Raíz del repositorio para los scripts de code/cloud (PC nueva, 2026-10-20). En el servidor cloud la raíz era fija, 'E:/TS-LIF'; el usuario no
quiere unidades virtuales ni copias fuera de la carpeta de trabajo, así que se calcula desde la ubicación de este fichero (code/cloud/../..).
Se puede forzar con la variable de entorno TSLIF_RAIZ. Siempre con barras '/' (como las rutas antiguas)."""
import os

RAIZ = os.environ.get('TSLIF_RAIZ') or os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
RAIZ = RAIZ.replace('\\', '/').rstrip('/')
