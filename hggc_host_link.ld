/* The relocatable PPU code can exceed the Host small code model's reach in
 * fully instantiated AOT builds. Place it after the Host sections so it cannot
 * separate .text from .got/.data/.bss. Keep it (and its 64-bit descriptor
 * references) intact here; the existing release post-process removes it after
 * device linking has produced the runtime .hggc_fatbin.
 */
SECTIONS
{
  .hggc_relfatbin : { *(.hggc_relfatbin) }
}
INSERT AFTER .bss;
