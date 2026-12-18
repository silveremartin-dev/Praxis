(function () {
  /**
   * Lightweight Three.js Binary + ASCII STL Loader (100% offline vendor script).
   * Compatible with Three.js r128+ global `THREE` namespace.
   */
  class STLLoader extends THREE.Loader {
    constructor(manager) {
      super(manager);
    }

    load(url, onLoad, onProgress, onError) {
      const scope = this;
      const loader = new THREE.FileLoader(this.manager);
      loader.setPath(this.path);
      loader.setResponseType('arraybuffer');
      loader.setRequestHeader(this.requestHeader);
      loader.setWithCredentials(this.withCredentials);
      loader.load(
        url,
        function (buffer) {
          try {
            onLoad(scope.parse(buffer));
          } catch (e) {
            if (onError) onError(e);
            else console.error(e);
            scope.manager.itemError(url);
          }
        },
        onProgress,
        onError
      );
    }

    parse(data) {
      function isBinary(buf) {
        const reader = new DataView(buf);
        const faceSize = 32 / 8 * 3 + 32 / 8 * 3 * 3 + 16 / 8;
        const nFaces = reader.getUint32(80, true);
        const expected = 80 + 32 / 8 + nFaces * faceSize;
        if (expected === reader.byteLength) return true;
        // Fallback header check for ASCII 'solid'
        const header = new Uint8Array(buf, 0, Math.min(80, buf.byteLength));
        let text = '';
        for (let i = 0; i < header.length; i++) text += String.fromCharCode(header[i]);
        return !text.trim().startsWith('solid');
      }

      function parseBinary(buf) {
        const reader = new DataView(buf);
        const faces = reader.getUint32(80, true);
        const geometry = new THREE.BufferGeometry();
        const vertices = new Float32Array(faces * 3 * 3);
        const normals = new Float32Array(faces * 3 * 3);
        let offset = 84;
        for (let face = 0; face < faces; face++) {
          const nx = reader.getFloat32(offset, true);
          const ny = reader.getFloat32(offset + 4, true);
          const nz = reader.getFloat32(offset + 8, true);
          offset += 12;
          for (let i = 0; i < 3; i++) {
            const idx = (face * 3 + i) * 3;
            vertices[idx] = reader.getFloat32(offset, true);
            vertices[idx + 1] = reader.getFloat32(offset + 4, true);
            vertices[idx + 2] = reader.getFloat32(offset + 8, true);
            normals[idx] = nx;
            normals[idx + 1] = ny;
            normals[idx + 2] = nz;
            offset += 12;
          }
          offset += 2; // attribute byte count
        }
        geometry.setAttribute('position', new THREE.BufferAttribute(vertices, 3));
        geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
        geometry.computeBoundingBox();
        return geometry;
      }

      function parseASCII(text) {
        const geometry = new THREE.BufferGeometry();
        const vertices = [];
        const normals = [];
        const patternFace = /facet\s+normal\s+([\d.+\-eE]+)\s+([\d.+\-eE]+)\s+([\d.+\-eE]+)[\s\S]*?endfacet/g;
        const patternVertex = /vertex\s+([\d.+\-eE]+)\s+([\d.+\-eE]+)\s+([\d.+\-eE]+)/g;
        let match;
        while ((match = patternFace.exec(text)) !== null) {
          const nx = parseFloat(match[1]);
          const ny = parseFloat(match[2]);
          const nz = parseFloat(match[3]);
          let vMatch;
          patternVertex.lastIndex = 0;
          while ((vMatch = patternVertex.exec(match[0])) !== null) {
            vertices.push(parseFloat(vMatch[1]), parseFloat(vMatch[2]), parseFloat(vMatch[3]));
            normals.push(nx, ny, nz);
          }
        }
        geometry.setAttribute('position', new THREE.Float32BufferAttribute(vertices, 3));
        geometry.setAttribute('normal', new THREE.Float32BufferAttribute(normals, 3));
        geometry.computeBoundingBox();
        return geometry;
      }

      const binData = data instanceof ArrayBuffer ? data : new TextEncoder().encode(String(data)).buffer;
      if (isBinary(binData)) {
        return parseBinary(binData);
      }
      const text = new TextDecoder().decode(new Uint8Array(binData));
      return parseASCII(text);
    }
  }

  THREE.STLLoader = STLLoader;
})();
