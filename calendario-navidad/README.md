# Nuestro Adviento

Calendario de Adviento para el 1 al 25 de diciembre. Cada puerta se abre en su día y, al azar, muestra:

- una **foto con una frase**,
- un **poema** (con un dibujo navideño), o
- **las dos cosas**: foto con frase y poema.

El día 25 es siempre la carta final con la foto `fotos/algun-dia.jpg`.

## Cómo personalizarlo

En `index.html`, busca `PERSONALIZA AQUÍ`:

- `CONFIG`: dedicatoria, firma, año y `semilla`. Cambia la semilla para barajar las sorpresas de otra forma (el reparto es fijo para la misma semilla, así no cambia al recargar).
- `FOTOS`: cada foto con su frase. Las imágenes van en `fotos/`.
- `POEMAS`: los poemas.
- `FINAL`: la carta del día 25.

El reparto sale solo: con 19 fotos y 12 poemas hay 12 días de foto, 5 de poema y 7 dobles.

Las fotos (`fotos/*.jpg`) no se suben al repositorio a propósito (están en `.gitignore`) para que sigan siendo privadas.

## Probarlo antes de diciembre

Abre `index.html#prueba` para ver todas las puertas abiertas.
