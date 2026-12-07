"""RAG de políticas con embeddings falsos: ranking, umbral, índice y errores."""

import json

import pytest

from agente_soporte.dominio import PoliticasNoDisponibles
from agente_soporte.politicas import BuscadorPoliticas, coseno
from agente_soporte.tools import crear_tools
from tests.fakes import EmbeddingsFalsos


def buscador(**kw) -> tuple[BuscadorPoliticas, EmbeddingsFalsos]:
    emb = EmbeddingsFalsos(falla=kw.pop("falla", False))
    return BuscadorPoliticas(emb, **kw), emb


def test_coseno():
    assert coseno([1, 0], [1, 0]) == pytest.approx(1.0)
    assert coseno([1, 0], [0, 1]) == pytest.approx(0.0)
    assert coseno([0, 0], [1, 0]) == 0.0  # vector nulo: sin división por cero


def test_devuelve_la_politica_mas_relevante_primero():
    b, _ = buscador(umbral=0.5)
    r = b.buscar("¿puedo cancelar si ya despaché?")
    assert r[0].politica.id == "POL-CANCELACIONES"
    assert r[0].relevancia >= r[-1].relevancia


def test_bajo_el_umbral_no_devuelve_nada():
    b, _ = buscador(umbral=0.5)
    assert b.buscar("¿cómo cambio mi contraseña?") == []


def test_respeta_k():
    b, _ = buscador(umbral=0.0)
    assert len(b.buscar("cancelar", k=1)) == 1


def test_indexa_una_sola_vez_y_recien_en_la_primera_busqueda():
    b, emb = buscador()
    assert emb.llamadas_documentos == 0  # arrancar no llama a la API
    b.buscar("cancelar")
    b.buscar("devolución")
    assert emb.llamadas_documentos == 1 and emb.llamadas_consulta == 2


def test_si_fallan_los_embeddings_es_error_de_dominio():
    b, _ = buscador(falla=True)
    with pytest.raises(PoliticasNoDisponibles):
        b.buscar("cancelar")


# ---------- Tool buscar_politica ----------

def tool_politica(mp, b):
    return next(t for t in crear_tools(mp, politicas=b) if t.name == "buscar_politica")


def test_sin_buscador_no_hay_tool(mp):
    assert "buscar_politica" not in [t.name for t in crear_tools(mp)]


def test_la_tool_devuelve_las_politicas(mp):
    b, _ = buscador(umbral=0.5)
    salida = json.loads(tool_politica(mp, b).invoke({"consulta": "¿puedo cancelar?"}))
    assert salida["politicas"][0]["titulo"] == "Cancelación de órdenes"


def test_sin_politica_relevante_lo_dice_y_pide_no_inventar(mp):
    b, _ = buscador(umbral=0.5)
    salida = json.loads(tool_politica(mp, b).invoke({"consulta": "¿cómo cambio la contraseña?"}))
    assert salida["resultado"] == "sin_politica"
    assert "no inventes" in salida["detalle"]


def test_si_falla_la_busqueda_vuelve_como_error_al_llm(mp):
    b, _ = buscador(falla=True)
    t = tool_politica(mp, b)
    msg = t.invoke({"type": "tool_call", "id": "c1", "name": t.name,
                    "args": {"consulta": "cancelar"}})
    assert msg.status == "error" and "no está disponible" in msg.content


def test_precalentar_calcula_el_indice_una_sola_vez():
    from agente_soporte.politicas import BuscadorPoliticas
    from tests.fakes import EmbeddingsFalsos

    class Contador(EmbeddingsFalsos):
        llamadas = 0

        def embed_documents(self, textos):
            Contador.llamadas += 1
            return super().embed_documents(textos)

    b = BuscadorPoliticas(Contador())
    b.precalentar()
    b.buscar("¿puedo cancelar?")
    assert Contador.llamadas == 1  # la búsqueda usó el índice ya calculado


def test_precalentar_con_la_api_caida_no_rompe():
    from agente_soporte.politicas import BuscadorPoliticas

    class Caidos:
        def embed_documents(self, textos):
            raise ConnectionError("503")

    BuscadorPoliticas(Caidos()).precalentar()  # solo loguea
