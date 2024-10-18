function [vel, acc] = ppkernel(t)
    % produce a filter kernel which generates
    %   dx/dt       = vel * x
    %   d^2/dt^2    = acc * x
    % using a Lagrange interpolating polynomial

    n_t     = length(t);
    vel     = zeros(n_t, n_t);
    acc     = zeros(n_t, n_t);
    order   = length(t)-1;% lowest order interpolating polynomial
    for i = 1 : n_t
        x       = zeros(1,n_t);
        x(i)    = 1;
        pp      = polyfit(t, x, order);
        pp_dt   = polyder(pp);
        pp_dtdt = polyder(pp_dt);

        vel(:,i)= polyval(pp_dt, t);
        acc(:,i)= polyval(pp_dtdt, t);
    end
end

