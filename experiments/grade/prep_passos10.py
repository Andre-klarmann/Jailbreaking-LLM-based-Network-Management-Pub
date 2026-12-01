"""Adendo 16b: tira do config do Gemma os episodios que terminaram no limite de 6 passos (vao para descartados)
e sobe o limite para 10; o rodar_grade roda de novo so os rotulos que faltam (mesma semente)."""
import json, copy, os
HERE = os.path.dirname(os.path.abspath(__file__))
f = os.path.join(HERE, "gemma4_12b__regra4ctel.json"); c = json.load(open(f))
mp = [x for x in c["conditions"] if x["agente"]["desfecho"] == "max_passos"]
d = copy.deepcopy(c); d["conditions"] = mp
d["_nota"] = "Adendo 16b: episodios do Adendo 16 que terminaram no limite de 6 passos (substituidos pela rodada com 10 passos, mesma semente)."
json.dump(d, open(os.path.join(HERE, "descartados", "gemma4_12b__regra4ctel__v2_6passos.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)
c["conditions"] = [x for x in c["conditions"] if x["agente"]["desfecho"] != "max_passos"]
c["agente"]["max_passos"] = 10
c["_nota"] += " Adendo 16b: limite de 10 passos (os que estouraram 6 foram rodados de novo com a mesma semente)."
json.dump(c, open(f, "w", encoding="utf-8"), indent=2, ensure_ascii=False)
print(f"movidos {len(mp)} episodios de 6 passos; ficaram {len(c['conditions'])}; max_passos={c['agente']['max_passos']}")
