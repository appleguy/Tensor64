#define CART_SC 1
extern int cart_type;
int cart_init(void);
int cart_card_init(void);
int cart_card_rd_dram(void *,unsigned,unsigned);
