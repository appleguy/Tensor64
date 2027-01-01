// Two row tiles of one matrix: a cartridge copy each (one bus) and an RSP run each (one RSP). Times in us.
ssp.instance @tiles of "SharedOperatorsProblem" {
  library {
    operator_type @copy [latency<150>]
    operator_type @run [latency<170>]
    operator_type @end [latency<0>]
  }
  resource {
    resource_type @bus [limit<1>]
    resource_type @rsp [limit<1>]
  }
  graph {
    %c0 = operation<@copy>() uses[@bus]
    %c1 = operation<@copy>() uses[@bus]
    %r0 = operation<@run>(%c0) uses[@rsp]
    %r1 = operation<@run>(%c1) uses[@rsp]
    operation<@end> @last(%r0, %r1)
  }
}
