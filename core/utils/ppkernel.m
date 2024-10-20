function [pos, vel, acc] = ppkernel(tfit, teval, order)
    % produce a filter kernel which generates
    %   dx/dt       = vel * x
    %   d^2/dt^2    = acc * x
    % using a Lagrange interpolating polynomial
    arguments
        tfit  (1,:)
        teval (1,:) = tfit
        order (1,1) = length(tfit)-1 % lowest order interpolating polynomial
    end

    n_fit   = length(tfit);
    n_eval  = length(teval);
    pos     = zeros(n_eval, n_fit);
    vel     = zeros(n_eval, n_fit);
    acc     = zeros(n_eval, n_fit);         

    for i = 1 : n_fit
        x       = zeros(1,n_fit);
        x(i)    = 1;
        pp      = polyfit(tfit, x, order);
        pp_dt   = polyder(pp);
        pp_dtdt = polyder(pp_dt);

        pos(:,i)= polyval(pp, teval);
        vel(:,i)= polyval(pp_dt, teval);
        acc(:,i)= polyval(pp_dtdt, teval);
    end
end

