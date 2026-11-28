# Nuestro Adviento

Calendario de Adviento para el 1 al 25 de diciembre. Cada puerta se abre en su día y muestra una foto, un poema, un dibujo o (el día 25) una carta.

## Cómo personalizarlo

1. **Fotos**: pon tus fotos en `fotos/` con estos nombres:
   `dia-02.jpg`, `dia-05.jpg`, `dia-08.jpg`, `dia-11.jpg`, `dia-14.jpg`, `dia-17.jpg`, `dia-20.jpg`, `dia-23.jpg`.
   Mientras no estén, sale un hueco que dice "Aquí irá nuestra foto".
2. **Textos**: en `index.html`, al principio del `<script>`, edita `CONFIG` (dedicatoria, firma, año) y `DIAS` (pies de foto, poemas y la carta del día 25).
3. **Tus propios dibujos**: en un día de tipo `dibujo`, añade `src: "fotos/mi-dibujo.jpg"` y se mostrará tu imagen en vez del dibujo incluido.

## Probarlo antes de diciembre

Abre `index.html#prueba` para ver todas las puertas abiertas. Sin `#prueba`, cada puerta solo se abre a partir de su fecha.
