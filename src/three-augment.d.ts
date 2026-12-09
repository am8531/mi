import 'three';

declare module 'three' {
  interface MeshToonMaterialProperties {
    flatShading?: boolean;
  }
}
